package com.victory.android;

import java.util.ArrayList;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;

/**
 * The launcher's model of what the loader is told, and the two files that tell it.
 *
 * <p>There is exactly one channel per kind of datum, and both already existed before
 * this launcher:
 *
 * <ul>
 *   <li>{@code files/victory/loader.env} - one {@code NAME=value} per line. The host
 *       reads it at the top of {@code android_main} and sets each line as an environment
 *       variable before the loader starts. Loader switches and the values this app
 *       <em>reports</em> to the title live here.
 *   <li>{@code files/victory/loader.args} - one loader argument per line, which is where
 *       the content source goes: {@code content:<dir>}, {@code files:[host:]port} and
 *       {@code source:local|stream|fallback}.
 * </ul>
 *
 * <p>This class is deliberately free of {@code android.*} imports so the parsing and
 * formatting rules can be unit tested on a plain JVM.
 */
public final class Settings {

    /** How the title's data reaches it. */
    public enum Streaming {
        /** Files on the phone, read directly. {@code source:local}. */
        LOCAL("source:local", "On-Device"),
        /** The tunnel's file service. {@code source:stream}. */
        STREAM("source:stream", "ADB Stream"),
        /** Local first, tunnel when the file is not there. {@code source:fallback}. */
        FALLBACK("source:fallback", "Hybrid");

        public final String argument;
        public final String label;

        Streaming(String argument, String label) {
            this.argument = argument;
            this.label = label;
        }

        static Streaming fromArgument(String line) {
            for (Streaming mode : values()) {
                if (mode.argument.equals(line.trim())) {
                    return mode;
                }
            }
            return LOCAL;
        }
    }

    /** What we report to the title as the console it is running on. */
    public enum Profile {
        SERIES_X("series_x", "Xbox Series X", "Series X", 10L << 30,
            "10 GiB GPU-optimal, 3.5 GiB standard", (10L << 30) + (7L << 29)),
        SERIES_S("series_s", "Xbox Series S", "Series S", 7_776L << 20,
            "7.6 GiB, one range", 7_776L << 20);

        public final String key;
        public final String label;
        /** The name that fits in a row of three chips. */
        public final String shortLabel;
        public final long titleMemoryBytes;
        public final String memoryLabel;
        /** The limit the loader answers with: GPU-optimal plus standard, as a console reports it. */
        public final long titleLimitBytes;

        Profile(String key, String label, String shortLabel, long titleMemoryBytes,
                String memoryLabel, long titleLimitBytes) {
            this.key = key;
            this.label = label;
            this.shortLabel = shortLabel;
            this.titleMemoryBytes = titleMemoryBytes;
            this.memoryLabel = memoryLabel;
            this.titleLimitBytes = titleLimitBytes;
        }

        static Profile fromKey(String value) {
            for (Profile profile : values()) {
                if (profile.key.equalsIgnoreCase(value == null ? "" : value.trim())) {
                    return profile;
                }
            }
            return SERIES_X;
        }
    }

    /** A resolution we can report. The title still picks its own backbuffer. */
    public static final int[][] RESOLUTIONS = {
        {1280, 720}, {1600, 900}, {1920, 1080}, {2560, 1440}, {3840, 2160},
    };

    public static final String KEY_CONSOLE = "GDK_CONSOLE";
    public static final String KEY_RESOLUTION = "GDK_RESOLUTION";
    /** Set by the launcher when the person asks for a run with no diagnostics. */
    public static final String KEY_SAFE_MODE = "GDK_SAFE_MODE";

    /** Every line of {@code loader.env}, in order, comments included. */
    private final List<String> envLines = new ArrayList<>();
    /** Arguments from {@code loader.args} that this class does not manage. */
    private final List<String> otherArguments = new ArrayList<>();

    private Profile profile = Profile.SERIES_X;
    /**
     * Whether {@code GDK_CONSOLE} is written at all.
     *
     * <p>A file without it means the loader's own default, which is Series X today. That
     * is a different run from one that says {@code series_x} out loud, and the difference
     * matters when two runs are being compared: the startup line records which one this
     * was. Off until a console is chosen or the file already names one.
     */
    private boolean consoleReported;
    private int width = 1920;
    private int height = 1080;
    private Streaming streaming = Streaming.STREAM;
    private String contentDirectory = "";
    private String tunnelHost = "127.0.0.1";
    private int tunnelPort = 7002;
    private boolean safeMode;
    private String logDirectory = "";

    public Profile profile() {
        return profile;
    }

    /** Chooses a console, which also means it is written to {@code loader.env}. */
    public void setProfile(Profile profile) {
        this.profile = profile;
        this.consoleReported = true;
    }

    /** True when the launcher writes {@code GDK_CONSOLE}; false leaves the loader's default. */
    public boolean consoleReported() {
        return consoleReported;
    }

    /** Stops writing {@code GDK_CONSOLE} altogether, so the run uses the loader's default. */
    public void setConsoleReported(boolean reported) {
        this.consoleReported = reported;
    }

    public int width() {
        return width;
    }

    public int height() {
        return height;
    }

    public String resolutionLabel() {
        return width + "x" + height;
    }

    public void setResolution(int width, int height) {
        this.width = width;
        this.height = height;
    }

    public Streaming streaming() {
        return streaming;
    }

    public void setStreaming(Streaming streaming) {
        this.streaming = streaming;
    }

    public String contentDirectory() {
        return contentDirectory;
    }

    public void setContentDirectory(String contentDirectory) {
        this.contentDirectory = contentDirectory == null ? "" : contentDirectory.trim();
    }

    public String tunnelHost() {
        return tunnelHost;
    }

    public void setTunnelHost(String host) {
        this.tunnelHost = host == null || host.trim().isEmpty() ? "127.0.0.1" : host.trim();
    }

    public int tunnelPort() {
        return tunnelPort;
    }

    public void setTunnelPort(int port) {
        this.tunnelPort = port > 0 && port < 65536 ? port : 7002;
    }

    public boolean safeMode() {
        return safeMode;
    }

    public void setSafeMode(boolean safeMode) {
        this.safeMode = safeMode;
    }

    public String logDirectory() {
        return logDirectory;
    }

    /** The directory a log would be written to; empty means the app's own files. */
    public void setLogDirectory(String logDirectory) {
        this.logDirectory = logDirectory == null ? "" : logDirectory.trim();
    }

    /** True when the tunnel is the way the title gets its files. */
    public boolean usesTunnel() {
        return streaming != Streaming.LOCAL;
    }

    /**
     * True when the phone's own files are part of the answer, which is when
     * {@code content:} means anything. The loader never consults the directory in
     * {@code source:stream}, so a run in that mode has no local root to name.
     */
    public boolean usesLocal() {
        return streaming != Streaming.STREAM;
    }

    // ---- loader.env ----------------------------------------------------

    /**
     * Replaces the {@code loader.env} contents and reads back the values this class
     * owns. Every other line - another switch, a comment, a blank - is kept exactly
     * where it was, so a file edited by hand survives a visit to a settings screen.
     */
    public void readEnvironment(String text) {
        envLines.clear();
        for (String line : text.split("\n", -1)) {
            envLines.add(line);
        }
        if (!envLines.isEmpty() && envLines.get(envLines.size() - 1).isEmpty()) {
            envLines.remove(envLines.size() - 1);
        }
        for (String line : envLines) {
            String trimmed = line.trim();
            if (trimmed.isEmpty() || trimmed.startsWith("#")) {
                continue;
            }
            int equals = trimmed.indexOf('=');
            if (equals <= 0) {
                continue;
            }
            String name = trimmed.substring(0, equals).trim();
            String value = trimmed.substring(equals + 1).trim();
            if (KEY_CONSOLE.equals(name)) {
                profile = Profile.fromKey(value);
                consoleReported = true;
            } else if (KEY_RESOLUTION.equals(name)) {
                applyResolution(value);
            } else if (KEY_SAFE_MODE.equals(name)) {
                safeMode = "1".equals(value) || "true".equalsIgnoreCase(value);
            }
        }
    }

    private void applyResolution(String value) {
        int x = value.indexOf('x');
        if (x <= 0) {
            return;
        }
        try {
            setResolution(Integer.parseInt(value.substring(0, x).trim()),
                Integer.parseInt(value.substring(x + 1).trim()));
        } catch (NumberFormatException ignored) {
            // A hand-edited value that is not a resolution is left alone rather than
            // silently replaced: the file is the record of what was asked for.
        }
    }

    /** The {@code loader.env} this model means, with the managed keys in place. */
    public String environmentText() {
        Map<String, String> managed = new LinkedHashMap<>();
        if (consoleReported) {
            managed.put(KEY_CONSOLE, profile.key);
        }
        managed.put(KEY_RESOLUTION, resolutionLabel());
        if (safeMode) {
            managed.put(KEY_SAFE_MODE, "1");
        }
        List<String> out = new ArrayList<>();
        List<String> written = new ArrayList<>();
        for (String line : envLines) {
            String trimmed = line.trim();
            String name = "";
            int equals = trimmed.indexOf('=');
            if (equals > 0) {
                name = trimmed.substring(0, equals).trim();
            }
            if (managed.containsKey(name)) {
                if (!written.contains(name)) {
                    out.add(name + "=" + managed.get(name));
                    written.add(name);
                }
                continue;
            }
            if (KEY_SAFE_MODE.equals(name) && !safeMode) {
                continue;
            }
            if (KEY_CONSOLE.equals(name) && !consoleReported) {
                continue;
            }
            out.add(line);
        }
        for (Map.Entry<String, String> entry : managed.entrySet()) {
            if (!written.contains(entry.getKey())) {
                out.add(entry.getKey() + "=" + entry.getValue());
            }
        }
        StringBuilder text = new StringBuilder();
        for (String line : out) {
            text.append(line).append('\n');
        }
        return text.toString();
    }

    // ---- loader.args ---------------------------------------------------

    public void readArguments(String text) {
        otherArguments.clear();
        if (text == null) {
            return;
        }
        for (String raw : text.split("\n")) {
            String line = raw.trim();
            if (line.isEmpty() || line.startsWith("#")) {
                continue;
            }
            if (line.startsWith("content:")) {
                contentDirectory = line.substring("content:".length()).trim();
            } else if (line.startsWith("files:")) {
                readTunnel(line.substring("files:".length()).trim());
            } else if (line.startsWith("source:")) {
                streaming = Streaming.fromArgument(line);
            } else {
                otherArguments.add(line);
            }
        }
    }

    private void readTunnel(String where) {
        int colon = where.lastIndexOf(':');
        if (colon >= 0 && where.indexOf('.') >= 0) {
            tunnelHost = where.substring(0, colon).trim();
            where = where.substring(colon + 1);
        } else {
            tunnelHost = "127.0.0.1";
        }
        try {
            tunnelPort = Integer.parseInt(where.trim());
        } catch (NumberFormatException ignored) {
            tunnelPort = 7002;
        }
    }

    /** The {@code loader.args} this model means. */
    public String argumentsText() {
        StringBuilder text = new StringBuilder();
        // The content root is a local-mode setting. `source:stream` never opens it, so
        // writing it there would name a directory the run does not read; the value stays
        // in the model and comes back when a local mode is chosen again.
        if (usesLocal() && !contentDirectory.isEmpty()) {
            text.append("content:").append(contentDirectory).append('\n');
        }
        if (usesTunnel()) {
            text.append("files:");
            if (!"127.0.0.1".equals(tunnelHost) && !"localhost".equalsIgnoreCase(tunnelHost)) {
                text.append(tunnelHost).append(':');
            }
            text.append(tunnelPort).append('\n');
        }
        text.append(streaming.argument).append('\n');
        for (String argument : otherArguments) {
            text.append(argument).append('\n');
        }
        return text.toString();
    }

    /** A one-line summary for the Play screen. */
    public String summary() {
        return profile.label + " / " + resolutionLabel() + " / "
            + streaming.label + (usesTunnel() ? " :" + tunnelPort : "");
    }

    /** A fresh model: the configuration this project has actually been running. */
    public static Settings defaults() {
        return defaults("");
    }

    /**
     * A fresh model whose local content root is {@code defaultContentDirectory}.
     *
     * <p>The loader has no default directory of its own: {@code source:local} with no
     * {@code content:} line names nothing, and every read the title makes fails. So the
     * caller that knows where the phone keeps its files - the app, which owns the
     * directory - supplies it, and a local run always names a real folder.
     */
    public static Settings defaults(String defaultContentDirectory) {
        Settings settings = new Settings();
        settings.readEnvironment("");
        settings.readArguments("files:7002\nsource:stream\n");
        settings.setContentDirectory(defaultContentDirectory);
        return settings;
    }
}
