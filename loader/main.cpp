// A probe: does FEXCore run x86-64 guest code on this device, and can the guest
// call back into the host?
//
// The guest blob below is hand-written x86-64. Each call into the host is a
// `mov eax, <index>; syscall`: FEXCore's syscall exit is the one place a guest
// can hand control to the host with its whole register state intact, so it is
// how the port's imports will reach the HLE. `rax` carries the index because it
// is the x86-64 return register, not an argument one (System V passes arguments
// in rdi, rsi, rdx, rcx, r8, r9), and the handler advances `rip` past the
// two-byte `syscall`.
//
// Expected output:
//   probe: guest entered
//   probe: call 1 -> rax 0x1111
//   probe: call 2 saw rbx 0x1111, returning 0x1112
//   probe: done, rax 0x1112 (want 0x1112)

#include <FEXCore/Config/Config.h>
#include <FEXCore/Core/Context.h>
#include <FEXCore/Debug/InternalThreadState.h>
#include <FEXCore/Core/CoreState.h>
#include <FEXCore/Core/HostFeatures.h>
#include <FEXCore/Core/SignalDelegator.h>
#include <FEXCore/HLE/SyscallHandler.h>
#include <FEXCore/Utils/Allocator.h>

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <sys/mman.h>

namespace {

// mov eax, 1; syscall; mov rbx, rax; mov eax, 2; syscall; mov eax, 0; syscall
constexpr uint8_t Guest[] = {
    0xB8, 0x01, 0x00, 0x00, 0x00, // mov eax, 1
    0x0F, 0x05,                   // syscall
    0x48, 0x89, 0xC3,             // mov rbx, rax
    0xB8, 0x02, 0x00, 0x00, 0x00, // mov eax, 2
    0x0F, 0x05,                   // syscall
    0x48, 0x89, 0xC3,             // mov rbx, rax (keep the result across the last call)
    0xB8, 0x00, 0x00, 0x00, 0x00, // mov eax, 0
    0x0F, 0x05,                   // syscall
};

class ProbeSyscalls final : public FEXCore::HLE::SyscallHandler, public FEXCore::Allocator::FEXAllocOperators {
public:
  void HandleSyscall(FEXCore::Core::CpuStateFrame* Frame) override {
    auto& State = Frame->State;
    const uint64_t Index = State.gregs[FEXCore::X86State::REG_RAX];
    switch (Index) {
    case 1:
      State.gregs[FEXCore::X86State::REG_RAX] = 0x1111;
      printf("probe: call 1 -> rax 0x%llx\n", static_cast<unsigned long long>(State.gregs[FEXCore::X86State::REG_RAX]));
      break;
    case 2:
      printf("probe: call 2 saw rbx 0x%llx, returning 0x1112\n", static_cast<unsigned long long>(State.gregs[FEXCore::X86State::REG_RBX]));
      State.gregs[FEXCore::X86State::REG_RAX] = State.gregs[FEXCore::X86State::REG_RBX] + 1;
      break;
    default: {
      // The third call's index went into rax, so the value it is checking is
      // the one the guest parked in rbx.
      const uint64_t Result = State.gregs[FEXCore::X86State::REG_RBX];
      printf("probe: done, rbx 0x%llx (want 0x1112)\n", static_cast<unsigned long long>(Result));
      fflush(stdout);
      _exit(Result == 0x1112 ? 0 : 1);
    }
    }
    // The `syscall` instruction is two bytes, as the Linux handler does it.
    State.rip += 2;
  }

  std::optional<FEXCore::ExecutableFileSectionInfo> LookupExecutableFileSection(FEXCore::Core::InternalThreadState*, uint64_t) override {
    return std::nullopt;
  }

  FEXCore::HLE::ExecutableRangeInfo QueryGuestExecutableRange(FEXCore::Core::InternalThreadState*, uint64_t) override {
    return {0, UINT64_MAX, true};
  }
};

// This FEX's SignalDelegator has nothing to implement: the configuration is
// handed to it and the JIT asks it for nothing else.
class ProbeSignals final : public FEXCore::SignalDelegator, public FEXCore::Allocator::FEXAllocOperators {};

} // namespace

int main() {
  FEXCore::Config::Initialize();

  FEXCore::HostFeatures Features {};
  // The machine description FEX's codegen reads: a 64-bit Linux-shaped process
  // (our host ABI is the Linux one), 64-byte lines, and LSE atomics, which
  // every ARMv8.1+ phone has.
  Features.DCacheLineLog2 = 6;
  Features.SupportsAtomics = true;
  Features.SupportsPreserveAllABI = true;
  Features.ProcessFeatures.Is64BitMode = true;
  Features.ProcessFeatures.HostType = FEXCore::HostFeatures::HostTypeEnum::Linux;

  auto CTX = FEXCore::Context::Context::CreateNewContext(Features);
  ProbeSignals Signals {};
  ProbeSyscalls Syscalls {};
  CTX->SetSignalDelegator(&Signals);
  CTX->SetSyscallHandler(&Syscalls);
  if (!CTX->InitCore()) {
    printf("probe: InitCore failed\n");
    return 2;
  }

  constexpr size_t GuestSize = 1 << 16;
  void* GuestMemory = mmap(nullptr, GuestSize, PROT_READ | PROT_WRITE | PROT_EXEC, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
  if (GuestMemory == MAP_FAILED) {
    printf("probe: guest memory failed\n");
    return 3;
  }
  memcpy(GuestMemory, Guest, sizeof(Guest));

  auto Thread = CTX->CreateThread();
  {
    auto Frame = Thread->CurrentFrame;
    Frame->State.rip = reinterpret_cast<uint64_t>(GuestMemory);
    // A stack below the code, inside the same mapping.
    Frame->State.gregs[FEXCore::X86State::REG_RSP] = reinterpret_cast<uint64_t>(GuestMemory) + GuestSize - 0x100;

    // 64-bit long mode needs a code segment described as such, as FEX's own
    // harness sets it up.
    static FEXCore::Core::CPUState::gdt_segment GDT[32] {};
    Frame->State.segment_arrays[FEXCore::Core::CPUState::SEGMENT_ARRAY_INDEX_GDT] = &GDT[0];
    Frame->State.segment_arrays[FEXCore::Core::CPUState::SEGMENT_ARRAY_INDEX_LDT] = &GDT[0];
    Frame->State.cs_idx = FEXCore::Core::CPUState::DEFAULT_USER_CS << 3;
    auto Segment = FEXCore::Core::CPUState::GetSegmentFromIndex(Frame->State, Frame->State.cs_idx);
    FEXCore::Core::CPUState::SetGDTBase(Segment, 0);
    FEXCore::Core::CPUState::SetGDTLimit(Segment, 0xF'FFFFU);
    Frame->State.cs_cached = FEXCore::Core::CPUState::CalculateGDTBase(*Segment);
    Segment->L = 1; // long mode
    Segment->D = 0;
  }

  printf("probe: guest entered\n");
  fflush(stdout);
  CTX->ExecuteThread(Thread);

  printf("probe: ExecuteThread returned without the guest finishing\n");
  return 4;
}
