package com.victory.android;

import static org.junit.Assert.assertEquals;
import static org.junit.Assert.assertFalse;
import static org.junit.Assert.assertTrue;

import org.junit.Test;

import java.io.File;
import java.io.IOException;
import java.nio.charset.StandardCharsets;
import java.nio.file.Files;

/**
 * The compile strip's reading: what the file says, what it does not, and what a stopped
 * port looks like. These are the cases that would otherwise be found on the phone, where
 * a fabricated denominator reads as a compile that is going nowhere.
 */
public final class CompileProgressTest {

    @Test
    public void theContractParses() {
        CompileProgress progress = CompileProgress.parse(
            "done=6051\ntotal=95369\nstate=compiling\n");
        assertTrue(progress.compiling());
        assertEquals(6051, progress.done);
        assertEquals(95369, progress.total);
        assertTrue(progress.knownTotal());
        assertEquals(6051f / 95369f, progress.fraction(), 0.0001f);
        assertEquals("6051 / 95369", progress.count());
    }

    @Test
    public void spacingCaseAndUnknownKeysAreTolerated() {
        CompileProgress progress = CompileProgress.parse(
            "  DONE = 12 \r\ntotal= 40 \r\nstate = Compiling \r\nnote=written by the port\r\n");
        assertTrue(progress.compiling());
        assertEquals("12 / 40", progress.count());
    }

    @Test
    public void aFileThatDefinesNoStateIsNotProgress() {
        assertEquals(CompileProgress.State.NONE, CompileProgress.parse("").state);
        assertEquals(CompileProgress.State.NONE, CompileProgress.parse(null).state);
        assertEquals(CompileProgress.State.NONE, CompileProgress.parse("garbage").state);
        assertEquals(CompileProgress.State.NONE, CompileProgress.parse("done=5\ntotal=10\n").state);
        assertEquals(CompileProgress.State.NONE,
            CompileProgress.parse("state=wobbling\ndone=5\ntotal=10\n").state);
    }

    @Test
    public void aZeroOrMissingTotalHasNoDenominator() {
        CompileProgress zero = CompileProgress.parse("state=compiling\ndone=6051\ntotal=0\n");
        assertTrue(zero.compiling());
        assertFalse(zero.knownTotal());
        assertEquals(-1f, zero.fraction(), 0.0001f);
        assertEquals("6051", zero.count());

        CompileProgress missing = CompileProgress.parse("state=compiling\ndone=6051\n");
        assertFalse(missing.knownTotal());
        assertEquals("6051", missing.count());
    }

    @Test
    public void aMissingOrUnreadableCountNeverBecomesAZero() {
        CompileProgress noDone = CompileProgress.parse("state=compiling\ntotal=95369\n");
        assertTrue(noDone.knownTotal());
        assertEquals(-1f, noDone.fraction(), 0.0001f);
        assertEquals("\u2014 / 95369", noDone.count());

        CompileProgress unreadable = CompileProgress.parse(
            "state=compiling\ndone=soon\ntotal=lots\n");
        assertFalse(unreadable.knownTotal());
        assertEquals(-1f, unreadable.fraction(), 0.0001f);
        assertEquals("", unreadable.count());

        CompileProgress negative = CompileProgress.parse("state=compiling\ndone=-4\ntotal=10\n");
        // A denominator it was given, a numerator it was not: the total stays, the count does not.
        assertEquals("\u2014 / 10", negative.count());
    }

    @Test
    public void aCountThatOvershootsItsTotalFillsTheBarWithoutExceedingIt() {
        CompileProgress progress = CompileProgress.parse("state=compiling\ndone=120\ntotal=100\n");
        assertEquals(1f, progress.fraction(), 0.0001f);
        assertEquals("120 / 100", progress.count());
    }

    @Test
    public void anAbsentFileIsNoProgress() throws IOException {
        File missing = new File(tempDir(), "not-written");
        assertEquals(CompileProgress.State.NONE,
            CompileProgress.read(missing, System.currentTimeMillis(), CompileProgress.STALE_MS).state);
    }

    @Test
    public void aCompilingFileIsOnlyProgressWhileItIsBeingRewritten() throws IOException {
        File file = write("state=compiling\ndone=6051\ntotal=95369\n");
        long written = 1_000_000L;
        assertTrue(file.setLastModified(written));

        assertEquals(CompileProgress.State.COMPILING,
            CompileProgress.read(file, written + 500, CompileProgress.STALE_MS).state);

        // Six seconds of silence is a port that stopped, whatever the last line said.
        assertEquals(CompileProgress.State.NONE,
            CompileProgress.read(file, written + 6000, CompileProgress.STALE_MS).state);
    }

    @Test
    public void aFinishedOrIdleFileStaysReadableWithoutBeingRewritten() throws IOException {
        File done = write("state=done\ndone=95369\ntotal=95369\n");
        long written = 1_000_000L;
        assertTrue(done.setLastModified(written));
        assertEquals(CompileProgress.State.DONE,
            CompileProgress.read(done, written + 600_000, CompileProgress.STALE_MS).state);

        File idle = write("state=idle\n");
        assertTrue(idle.setLastModified(written));
        assertEquals(CompileProgress.State.IDLE,
            CompileProgress.read(idle, written + 600_000, CompileProgress.STALE_MS).state);
    }

    private static File tempDir() throws IOException {
        File dir = Files.createTempDirectory("victory-compile").toFile();
        dir.deleteOnExit();
        return dir;
    }

    private static File write(String text) throws IOException {
        File file = File.createTempFile("compile-progress", ".txt", tempDir());
        Files.write(file.toPath(), text.getBytes(StandardCharsets.UTF_8));
        file.deleteOnExit();
        return file;
    }
}
