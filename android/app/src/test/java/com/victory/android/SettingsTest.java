package com.victory.android;

import static org.junit.Assert.assertEquals;
import static org.junit.Assert.assertFalse;
import static org.junit.Assert.assertTrue;

import org.junit.Test;

/**
 * The settings model, without Android on the classpath.
 *
 * <p>Both files the loader reads are edited by hand as often as by this app, so the
 * tests are mostly about what survives a round trip: comments, switches the launcher
 * does not own, and arguments it does not understand must all come back out exactly
 * as they went in.
 */
public final class SettingsTest {

    @Test
    public void defaultsAreWhatThisProjectRunsOn() {
        Settings settings = Settings.defaults();
        assertEquals(Settings.Profile.SERIES_X, settings.profile());
        assertEquals(1920, settings.width());
        assertEquals(1080, settings.height());
        assertEquals(Settings.Streaming.STREAM, settings.streaming());
        assertEquals(7002, settings.tunnelPort());
        assertEquals("127.0.0.1", settings.tunnelHost());
        assertFalse(settings.safeMode());
        assertFalse(settings.consoleReported());
        assertEquals("files:7002\nsource:stream\n", settings.argumentsText());
    }

    @Test
    public void aConsoleIsWrittenOnlyWhenOneIsChosen() {
        Settings settings = Settings.defaults();
        assertFalse(settings.consoleReported());
        String unset = settings.environmentText();
        assertFalse(unset.contains(Settings.KEY_CONSOLE));
        assertTrue(unset.contains("GDK_RESOLUTION=1920x1080"));
        assertFalse(unset.contains(Settings.KEY_SAFE_MODE));

        settings.setProfile(Settings.Profile.SERIES_X);
        assertTrue(settings.environmentText().contains("GDK_CONSOLE=series_x"));

        settings.setConsoleReported(false);
        assertFalse(settings.environmentText().contains(Settings.KEY_CONSOLE));
    }

    @Test
    public void aConsoleAlreadyInTheFileCountsAsChosen() {
        Settings settings = Settings.defaults();
        settings.readEnvironment("GDK_CONSOLE=series_s\n");
        assertTrue(settings.consoleReported());
        assertEquals(Settings.Profile.SERIES_S, settings.profile());
        assertTrue(settings.environmentText().contains("GDK_CONSOLE=series_s"));
    }

    @Test
    public void safeModeAddsAndRemovesItsKey() {
        Settings settings = Settings.defaults();
        settings.setSafeMode(true);
        assertTrue(settings.environmentText().contains("GDK_SAFE_MODE=1"));
        settings.setSafeMode(false);
        assertFalse(settings.environmentText().contains(Settings.KEY_SAFE_MODE));
    }

    @Test
    public void unknownEnvironmentLinesSurviveUntouched() {
        Settings settings = Settings.defaults();
        settings.readEnvironment("""
            # a comment this app must not eat
            GDK_WATCH=0x21B8960
            SOMETHING_ELSE = kept as written
            GDK_CONSOLE=series_s
            GDK_RESOLUTION=2560x1440
            """);
        String env = settings.environmentText();
        assertTrue(env.contains("# a comment this app must not eat"));
        assertTrue(env.contains("GDK_WATCH=0x21B8960"));
        assertTrue(env.contains("SOMETHING_ELSE = kept as written"));
        assertEquals(Settings.Profile.SERIES_S, settings.profile());
        assertEquals(2560, settings.width());
        assertEquals(1440, settings.height());
    }

    @Test
    public void managedKeysAreRewrittenInPlaceNotDuplicated() {
        Settings settings = Settings.defaults();
        settings.readEnvironment("GDK_CONSOLE=series_s\nGDK_RESOLUTION=1280x720\n");
        settings.setProfile(Settings.Profile.SERIES_X);
        String env = settings.environmentText();
        assertEquals(1, count(env, "GDK_CONSOLE="));
        assertEquals(1, count(env, "GDK_RESOLUTION="));
        assertTrue(env.contains("GDK_CONSOLE=series_x"));
        // The file's resolution wins: changing the profile does not touch it.
        assertTrue(env.contains("GDK_RESOLUTION=1280x720"));
    }

    @Test
    public void argumentsRoundTripThroughTheModel() {
        Settings settings = Settings.defaults();
        settings.readArguments("""
            content:/sdcard/victory
            files:10.0.2.2:7010
            source:fallback
            -some-other-switch
            """);
        assertEquals("/sdcard/victory", settings.contentDirectory());
        assertEquals("10.0.2.2", settings.tunnelHost());
        assertEquals(7010, settings.tunnelPort());
        assertEquals(Settings.Streaming.FALLBACK, settings.streaming());
        String args = settings.argumentsText();
        assertEquals("content:/sdcard/victory\nfiles:10.0.2.2:7010\nsource:fallback\n"
            + "-some-other-switch\n", args);
    }

    @Test
    public void localContentKeepsNoTunnelLine() {
        Settings settings = Settings.defaults();
        settings.setStreaming(Settings.Streaming.LOCAL);
        assertEquals("source:local\n", settings.argumentsText());
    }

    @Test
    public void localModeNamesTheFolderItReads() {
        Settings settings = Settings.defaults("/sdcard/Android/data/com.victory.android/files/victory/content");
        settings.setStreaming(Settings.Streaming.LOCAL);
        assertTrue(settings.usesLocal());
        assertFalse(settings.usesTunnel());
        assertEquals("content:/sdcard/Android/data/com.victory.android/files/victory/content\n"
            + "source:local\n", settings.argumentsText());
    }

    @Test
    public void streamModeNamesNoLocalFolder() {
        // The loader never opens the directory in `source:stream`, so a run in that mode
        // must not claim one. The value stays in the model for the next local run.
        Settings settings = Settings.defaults("/sdcard/victory/content");
        assertFalse(settings.usesLocal());
        assertTrue(settings.usesTunnel());
        assertEquals("files:7002\nsource:stream\n", settings.argumentsText());
        assertEquals("/sdcard/victory/content", settings.contentDirectory());
    }

    @Test
    public void hybridNamesTheFolderAndTheTunnel() {
        Settings settings = Settings.defaults("/sdcard/victory/content");
        settings.setStreaming(Settings.Streaming.FALLBACK);
        assertEquals("content:/sdcard/victory/content\nfiles:7002\nsource:fallback\n",
            settings.argumentsText());
    }

    @Test
    public void theFolderSurvivesAModeRoundTrip() {
        Settings settings = Settings.defaults("/sdcard/victory/content");
        settings.setStreaming(Settings.Streaming.LOCAL);
        String local = settings.argumentsText();
        settings.setStreaming(Settings.Streaming.STREAM);
        assertEquals("files:7002\nsource:stream\n", settings.argumentsText());
        settings.setStreaming(Settings.Streaming.LOCAL);
        assertEquals(local, settings.argumentsText());
    }

    @Test
    public void aLocalRunWithNoFolderIsTheConfigurationThatCannotWork() {
        // `source:local` with no `content:` line leaves the loader with no directory at
        // all - HasLocal() is false and every read fails - so the app supplies a default
        // and this test pins the failure the default exists to prevent.
        Settings settings = Settings.defaults();
        settings.setStreaming(Settings.Streaming.LOCAL);
        assertEquals("", settings.contentDirectory());
        assertEquals("source:local\n", settings.argumentsText());
        assertTrue(Settings.defaults("/sdcard/victory/content").contentDirectory()
            .equals("/sdcard/victory/content"));
    }

    @Test
    public void aBadPortFallsBackAndAnUnparseableResolutionIsLeftAlone() {
        Settings settings = Settings.defaults();
        settings.setTunnelPort(0);
        assertEquals(7002, settings.tunnelPort());
        settings.setTunnelPort(70000);
        assertEquals(7002, settings.tunnelPort());
        settings.readEnvironment("GDK_RESOLUTION=not-a-resolution\n");
        assertEquals(1920, settings.width());
        assertEquals(1080, settings.height());
    }

    @Test
    public void eachProfileCarriesTheLimitTheLoaderAnswersWith() {
        // GPU-optimal plus standard, the pair victory-gpu's Console::title_memory publishes.
        assertEquals((10L << 30) + (7L << 29), Settings.Profile.SERIES_X.titleLimitBytes);
        assertEquals(7_776L << 20, Settings.Profile.SERIES_S.titleLimitBytes);
        assertTrue(Settings.Profile.SERIES_X.titleLimitBytes
            > Settings.Profile.SERIES_S.titleLimitBytes);
    }

    @Test
    public void summaryNamesTheProfileResolutionAndTunnel() {
        Settings settings = Settings.defaults();
        settings.setProfile(Settings.Profile.SERIES_S);
        settings.setResolution(2560, 1440);
        String summary = settings.summary();
        assertTrue(summary.contains("Xbox Series S"));
        assertTrue(summary.contains("2560x1440"));
        assertTrue(summary.contains("7002"));
    }

    private static int count(String text, String needle) {
        int total = 0;
        int at = text.indexOf(needle);
        while (at >= 0) {
            total++;
            at = text.indexOf(needle, at + needle.length());
        }
        return total;
    }
}
