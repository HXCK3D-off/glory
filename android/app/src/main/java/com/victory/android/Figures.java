package com.victory.android;

import java.util.Locale;

/**
 * The arithmetic the screens do, kept out of the views so it can be tested on a JVM.
 *
 * <p>Three things live here: how a percentage becomes a bar, what the header calls the
 * port's state, and how a console's title memory splits into its two ranges. They are
 * here rather than inline in the views because a bar that says 99% and a bar that looks
 * full are different claims, and a test is cheaper than a screenshot.
 */
final class Figures {

    private Figures() {
    }

    /** A percentage as the bar's share of its track: 0 at nothing, 1 at 100. */
    static float fraction(int percent) {
        int clamped = Math.max(0, Math.min(100, percent));
        return clamped / 100f;
    }

    /**
     * How many pixels of a track the bar fills.
     *
     * <p>Anything under 100 stops one pixel short, so a bar that is nearly full never
     * reads as full on a narrow track, and a bar at 0 draws nothing at all.
     */
    static int barWidth(int trackWidth, int percent) {
        if (trackWidth <= 0) {
            return 0;
        }
        int width = Math.round(trackWidth * fraction(percent));
        if (percent < 100) {
            width = Math.min(width, trackWidth - 1);
        }
        return Math.max(0, Math.min(trackWidth, width));
    }

    /** What the header's pill calls the port. */
    enum PortState {
        IDLE, RUNNING, STALLED;

        String word() {
            return name().toLowerCase(Locale.US);
        }
    }

    /**
     * The state the header shows: nothing has presented yet, the title is presenting,
     * or it stopped. The threshold is the HUD's own, so the two never disagree.
     */
    static PortState portState(long presents, long presentAgeMillis) {
        if (presents <= 0) {
            return PortState.IDLE;
        }
        return presentAgeMillis >= 0 && presentAgeMillis < Meters.STALL_MILLIS
            ? PortState.RUNNING : PortState.STALLED;
    }

    /**
     * The share of a console's title-memory limit that its GPU-optimal range takes.
     * Series X is two ranges and this is the split the Settings card draws; Series S is
     * one range and this is 1.
     */
    static float memoryFraction(long titleBytes, long limitBytes) {
        if (limitBytes <= 0 || titleBytes <= 0) {
            return 0f;
        }
        return Math.max(0f, Math.min(1f, (float) titleBytes / (float) limitBytes));
    }

    /** What became of the last run, as far as this process can prove it. */
    enum RunState {
        /** No run is recorded at all. */
        NONE,
        /** The record says running and this process started the run, so it is alive. */
        RUNNING,
        /** The game activity wrote its ending. */
        ENDED,
        /** The record says running but this process began after it did: nothing finished it. */
        INTERRUPTED
    }

    /**
     * How far apart a run's start and this process's start may be and still be the same
     * run: two clocks, one written to a file, one derived from the process's uptime.
     */
    private static final long PROCESS_SLACK_MILLIS = 2000;

    /**
     * The last run's state, told apart from the marker a dead process leaves behind.
     *
     * <p>{@code run.state} is written by the game activity when it finishes, so a crash,
     * a force-stop or a reboot leaves it at {@code running} for ever. The run was started
     * by this process, though, so a record written before this process existed cannot
     * describe a run that is still alive — that is the witness, and it is the only one
     * that is right in both directions. The presents counter is not: this title loads for
     * minutes before its first frame, so a live run that has not presented yet would be
     * called killed, and so would a live run whose host library failed to load.
     */
    static RunState runState(String persisted, long runStartedMillis, long processStartedMillis) {
        if ("ended".equals(persisted)) {
            return RunState.ENDED;
        }
        if (!"running".equals(persisted)) {
            return RunState.NONE;
        }
        return runStartedMillis >= processStartedMillis - PROCESS_SLACK_MILLIS
            ? RunState.RUNNING : RunState.INTERRUPTED;
    }
}
