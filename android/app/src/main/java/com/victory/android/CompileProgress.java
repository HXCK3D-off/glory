package com.victory.android;

import java.io.File;
import java.io.IOException;
import java.nio.charset.StandardCharsets;
import java.nio.file.Files;

/**
 * How far the port has got through compiling its pipelines, read from the file it writes.
 *
 * <p>The port publishes {@code files/victory/compile-progress}, at most twice a second, as
 * lines of {@code key=value}: {@code done}, {@code total} and
 * {@code state=compiling|done|idle}. The HUD reads it on the tick it already runs and shows
 * one strip while the port is compiling; when it is not, the HUD looks exactly as it did.
 *
 * <p>Two things are deliberately not guessed. A total of zero, a missing total, or a
 * numerator that will not parse leaves the bar indeterminate and the count honest instead
 * of inventing a denominator — a bar at "6051 / 95369" and a bar at "6051 / 0" make
 * different claims, and only one of them was given. And a file that says {@code compiling}
 * but has not been written for a second and a half is no progress at all: a port that
 * stopped does not always say so, and a bar frozen at its last count would be a claim
 * about a compile that is not running.
 */
final class CompileProgress {

    enum State {
        /** No file, no reading, or nothing the contract defines. */
        NONE,
        /** The port is up and has not started compiling. */
        IDLE,
        /** Pipelines are being compiled now. */
        COMPILING,
        /** Compilation finished. */
        DONE
    }

    /** The port rewrites twice a second, so a second and a half of silence is a stopped port. */
    static final long STALE_MS = 1500;

    static final CompileProgress NONE = new CompileProgress(State.NONE, 0, false, 0);

    final State state;
    /** Pipelines compiled, when the file said a number this can read. */
    final long done;
    private final boolean doneKnown;
    /** Pipelines to compile, or 0 when the port has not given a total. */
    final long total;

    private CompileProgress(State state, long done, boolean doneKnown, long total) {
        this.state = state;
        this.done = done;
        this.doneKnown = doneKnown;
        this.total = total;
    }

    /** The file's text as a state, or {@link #NONE} when it defines none. */
    static CompileProgress parse(String text) {
        if (text == null) {
            return NONE;
        }
        State state = State.NONE;
        long done = 0;
        boolean doneKnown = false;
        long total = 0;
        for (String line : text.split("\n")) {
            int equals = line.indexOf('=');
            if (equals <= 0) {
                continue;
            }
            String key = line.substring(0, equals).trim().toLowerCase(java.util.Locale.US);
            String value = line.substring(equals + 1).trim();
            switch (key) {
                case "state" -> state = stateOf(value);
                case "done" -> {
                    long parsed = number(value);
                    doneKnown = parsed >= 0;
                    done = Math.max(0, parsed);
                }
                case "total" -> total = Math.max(0, number(value));
                default -> {
                    // A key this build does not know is not its business.
                }
            }
        }
        return new CompileProgress(state, done, doneKnown, total);
    }

    /**
     * The file as it stands, or {@link #NONE} when it is absent, unreadable, defines no
     * state, or claims to be compiling without having been written lately.
     *
     * <p>{@code nowMillis} and {@code staleMillis} are arguments so the staleness rule can
     * be tested without waiting for a clock, which is the part of this that is easiest to
     * get quietly wrong.
     */
    static CompileProgress read(File file, long nowMillis, long staleMillis) {
        if (file == null || !file.isFile()) {
            return NONE;
        }
        long written = file.lastModified();
        String text;
        try {
            text = new String(Files.readAllBytes(file.toPath()), StandardCharsets.UTF_8);
        } catch (IOException error) {
            return NONE;
        }
        CompileProgress progress = parse(text);
        if (progress.state == State.NONE) {
            return NONE;
        }
        if (progress.state == State.COMPILING && written > 0 && nowMillis - written > staleMillis) {
            return NONE;
        }
        return progress;
    }

    private static State stateOf(String value) {
        return switch (value.toLowerCase(java.util.Locale.US)) {
            case "compiling" -> State.COMPILING;
            case "done" -> State.DONE;
            case "idle" -> State.IDLE;
            default -> State.NONE;
        };
    }

    /** A non-negative integer, or -1 when the text is not one. */
    private static long number(String value) {
        try {
            long parsed = Long.parseLong(value);
            return parsed < 0 ? -1 : parsed;
        } catch (NumberFormatException error) {
            return -1;
        }
    }

    boolean compiling() {
        return state == State.COMPILING;
    }

    /** Whether the port gave a denominator this can divide by. */
    boolean knownTotal() {
        return total > 0;
    }

    /** How much of the bar is filled: 0 to 1, or -1 when there is no denominator. */
    float fraction() {
        if (!knownTotal() || !doneKnown) {
            return -1f;
        }
        return Math.max(0f, Math.min(1f, (float) done / (float) total));
    }

    /**
     * The numbers the strip shows on its right: {@code 6051 / 95369} with a total,
     * {@code 6051} when the port gave none, and nothing at all when it gave no count.
     */
    String count() {
        if (knownTotal() && doneKnown) {
            return done + " / " + total;
        }
        if (knownTotal()) {
            return "\u2014 / " + total;
        }
        return doneKnown ? Long.toString(done) : "";
    }
}
