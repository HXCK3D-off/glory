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
}
