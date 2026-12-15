package com.victory.android;

import static org.junit.Assert.assertEquals;
import static org.junit.Assert.assertTrue;

import org.junit.Test;

/**
 * The arithmetic behind the bars and the header: the parts of the redesign that can be
 * wrong without looking wrong.
 */
public final class FiguresTest {

    @Test
    public void aPercentageBecomesAFractionAndIsClamped() {
        assertEquals(0f, Figures.fraction(0), 0.0001f);
        assertEquals(0.45f, Figures.fraction(45), 0.0001f);
        assertEquals(1f, Figures.fraction(100), 0.0001f);
        assertEquals(0f, Figures.fraction(-20), 0.0001f);
        assertEquals(1f, Figures.fraction(140), 0.0001f);
    }

    @Test
    public void aBarUnderAHundredStopsShortOfFull() {
        assertEquals(0, Figures.barWidth(100, 0));
        assertEquals(50, Figures.barWidth(100, 50));
        assertEquals(100, Figures.barWidth(100, 100));
        assertEquals(99, Figures.barWidth(100, 99));
        // A narrow track is where rounding would otherwise draw a full bar at 99%.
        assertEquals(4, Figures.barWidth(5, 99));
        assertTrue(Figures.barWidth(5, 99) < 5);
    }

    @Test
    public void aBarNeverExceedsItsTrackOrGoesNegative() {
        assertEquals(0, Figures.barWidth(0, 50));
        assertEquals(0, Figures.barWidth(-10, 50));
        assertEquals(100, Figures.barWidth(100, 400));
        for (int width = 0; width < 40; width++) {
            for (int percent = -5; percent <= 105; percent++) {
                int filled = Figures.barWidth(width, percent);
                assertTrue("width " + width + " at " + percent + "% gave " + filled,
                    filled >= 0 && filled <= Math.max(0, width));
            }
        }
    }

    @Test
    public void theHeaderSaysWhatIsActuallyHappening() {
        assertEquals(Figures.PortState.IDLE, Figures.portState(0, -1));
        assertEquals(Figures.PortState.IDLE, Figures.portState(-1, 0));
        assertEquals(Figures.PortState.RUNNING, Figures.portState(1, 0));
        assertEquals(Figures.PortState.RUNNING, Figures.portState(9000, Meters.STALL_MILLIS - 1));
        assertEquals(Figures.PortState.STALLED, Figures.portState(9000, Meters.STALL_MILLIS));
        // A count with no age is not evidence the title is still drawing.
        assertEquals(Figures.PortState.STALLED, Figures.portState(9000, -1));
    }

    @Test
    public void theStateWordIsTheOneThePillShows() {
        assertEquals("idle", Figures.PortState.IDLE.word());
        assertEquals("running", Figures.PortState.RUNNING.word());
        assertEquals("stalled", Figures.PortState.STALLED.word());
    }

    @Test
    public void theConsoleMemorySplitIsTheProfilesOwnNumbers() {        Settings.Profile seriesX = Settings.Profile.SERIES_X;
        float split = Figures.memoryFraction(seriesX.titleMemoryBytes, seriesX.titleLimitBytes);
        // 10 GiB GPU-optimal of 13.5 GiB: the bar is three quarters full, not full.
        assertEquals(0.7407f, split, 0.001f);
        Settings.Profile seriesS = Settings.Profile.SERIES_S;
        assertEquals(1f, Figures.memoryFraction(seriesS.titleMemoryBytes,
            seriesS.titleLimitBytes), 0.0001f);
        assertEquals(0f, Figures.memoryFraction(0, 0), 0.0001f);
        assertEquals(0f, Figures.memoryFraction(5, 0), 0.0001f);
        assertEquals(0f, Figures.memoryFraction(0, 5), 0.0001f);
    }

    @Test
    public void aKilledRunIsNotReportedAsRunning() {
        long now = 1_800_000_000_000L;
        // The game activity writes the ending; a crash, a force-stop or a reboot leaves
        // `run.state=running` behind. A process that began after the run did cannot be
        // running it.
        assertEquals(Figures.RunState.INTERRUPTED, Figures.runState("running", now, now + 60_000));
        assertEquals(Figures.RunState.ENDED, Figures.runState("ended", now, now + 60_000));
        assertEquals(Figures.RunState.NONE, Figures.runState(null, 0, now));
        // A record whose start time is missing cannot be a live run.
        assertEquals(Figures.RunState.INTERRUPTED, Figures.runState("running", 0, now));
    }

    @Test
    public void aTitleStillLoadingIsStillRunning() {
        long now = 1_800_000_000_000L;
        // This title loads for minutes before its first frame, so "no present yet" is not
        // evidence of a dead run: a run this process started is alive until something
        // writes its ending.
        assertEquals(Figures.RunState.RUNNING, Figures.runState("running", now, now - 90_000));
        // The same instant, allowing for the two clocks the two numbers come from.
        assertEquals(Figures.RunState.RUNNING, Figures.runState("running", now, now));
        assertEquals(Figures.RunState.RUNNING, Figures.runState("running", now, now + 1_000));
    }
}
