package com.victory.android;

import android.content.Context;
import android.os.Build;
import android.os.SystemClock;
import android.provider.Settings;
import android.view.Display;
import android.view.WindowManager;

import java.io.File;
import java.io.IOException;
import java.util.Locale;

/**
 * One reading of everything this app can see about the machine it is on, plus the
 * two settings files and the last run, as text.
 *
 * <p>It exists for two jobs: the person pressing "Export report" after a run that
 * went wrong, and the person reading the Status tab. Both need the same honesty
 * rules as the meters - a value that cannot be read is named as unreadable rather
 * than filled in - because this report is what a later session will trust.
 */
public final class Diagnostics {

    private Diagnostics() {
    }

    public static String text(Context context, Store store) {
        Meters.Sample sample = new Meters().sample();
        StringBuilder out = new StringBuilder();
        out.append("glory launcher report\n");
        out.append("written ").append(Util.stamp(System.currentTimeMillis())).append('\n');
        out.append("build ").append(BuildConfig.BUILD_STAMP)
            .append(", version ").append(version(context)).append("\n\n");

        out.append("This device\n");
        out.append("  ").append(Build.MANUFACTURER).append(' ').append(Build.MODEL)
            .append(" (").append(Build.DEVICE).append(", hardware ").append(Build.HARDWARE)
            .append(")\n");
        out.append("  Android ").append(Build.VERSION.RELEASE)
            .append(" (SDK ").append(Build.VERSION.SDK_INT).append("), ")
            .append(String.join(", ", Build.SUPPORTED_ABIS)).append('\n');
        out.append("  SoC ").append(soc()).append('\n');
        String display = display(context);
        if (display != null) {
            out.append("  display ").append(display).append('\n');
        }
        out.append('\n');

        out.append("This app\n");
        out.append("  pid ").append(android.os.Process.myPid())
            .append(", uid ").append(android.os.Process.myUid()).append('\n');
        out.append("  overlay windows: ").append(overlayPermission(context) ? "permitted" : "not permitted")
            .append('\n');
        File title = store.titleExecutable();
        out.append("  title ").append(title.getAbsolutePath()).append(": ")
            .append(title.isFile() ? Util.bytes(title.length()) : "missing").append('\n');
        out.append("  data ").append(store.victoryDir().getAbsolutePath()).append('\n');
        out.append('\n');

        out.append("One reading, not a history\n");
        out.append(Util.labelled("  RAM", sample.ramLine(), 6)).append('\n');
        out.append(Util.labelled("  CPU", sample.cpuLine(), 6)).append('\n');
        out.append(Util.labelled("  GPU", sample.gpuLine()
            + (sample.gpuPercent == null ? "" : " from " + sample.gpuSource), 6)).append('\n');
        if (sample.gpuMaxClockHz > 0) {
            out.append(Util.labelled("  clock", (sample.gpuClockHz / 1_000_000) + " MHz of "
                + (sample.gpuMaxClockHz / 1_000_000) + " MHz", 6)).append('\n');
        }
        String gpuModel = Util.text("/sys/class/kgsl/kgsl-3d0/gpu_model");
        if (gpuModel != null) {
            out.append(Util.labelled("  model", Util.trim(gpuModel, 80), 6)).append('\n');
        }
        out.append(Util.labelled("  frames", sample.fpsLine(), 6)).append('\n');
        out.append(Util.labelled("  gap", sample.jitterLine(), 6)).append('\n');
        out.append('\n');

        out.append("Settings, as the loader will read them\n");
        section(out, store.envFile());
        section(out, store.argsFile());
        section(out, store.propertiesFile());
        out.append('\n');

        out.append("Last run\n");
        for (String line : new LastRun(store).read().describe().split("\n")) {
            out.append("  ").append(line).append('\n');
        }
        out.append('\n');

        out.append("The title's own log\n");
        out.append("  The loader and the title log to logcat from this process, so this app's\n");
        out.append("  own lines are the run's lines. `logcat -d` reads the app's own messages\n");
        out.append("  without READ_LOGS; everything else needs the grant:\n");
        out.append("    adb shell pm grant ").append(context.getPackageName())
            .append(" android.permission.READ_LOGS\n");
        return out.toString();
    }

    /**
     * Writes the report and the logcat tail this app is allowed to read. Returns the
     * file, or null with {@code error[0]} set.
     */
    public static File export(Context context, Store store, String[] error) {
        StringBuilder out = new StringBuilder(text(context, store));
        out.append('\n');
        String logcat = Util.shell("logcat", "-d", "-v", "time", "-t", "5000");
        if (logcat == null || logcat.trim().isEmpty()) {
            out.append("logcat: nothing was readable. The export holds only what this report\n");
            out.append("gathered above; see the grant line for the title's own lines.\n");
        } else {
            String[] lines = logcat.split("\n");
            out.append("logcat tail, last ").append(lines.length).append(" lines this app could read\n");
            out.append("----------------------------------------------------------------\n");
            out.append(logcat);
            if (!logcat.endsWith("\n")) {
                out.append('\n');
            }
        }
        File file = store.exportedLog();
        try {
            Store.write(file, out.toString());
            return file;
        } catch (IOException failure) {
            error[0] = "could not write " + file + ": " + failure.getMessage();
            return null;
        }
    }

    public static boolean overlayPermission(Context context) {
        return Settings.canDrawOverlays(context);
    }

    private static void section(StringBuilder out, File file) {
        out.append("--- ").append(file.getAbsolutePath()).append(" ---\n");
        String content = Store.read(file);
        out.append(content.isEmpty() ? "(empty or absent)\n" : content);
        if (!content.isEmpty() && !content.endsWith("\n")) {
            out.append('\n');
        }
    }

    private static String soc() {
        String model = Build.SOC_MODEL;
        String maker = Build.SOC_MANUFACTURER;
        if (model == null || model.isEmpty() || Build.UNKNOWN.equals(model)) {
            return "not published by this build of Android";
        }
        return (maker == null || Build.UNKNOWN.equals(maker) ? "" : maker + " ") + model;
    }

    private static String display(Context context) {
        WindowManager manager = (WindowManager) context.getSystemService(Context.WINDOW_SERVICE);
        if (manager == null) {
            return null;
        }
        Display display = manager.getDefaultDisplay();
        if (display == null) {
            return null;
        }
        android.util.DisplayMetrics metrics = new android.util.DisplayMetrics();
        display.getRealMetrics(metrics);
        return String.format(Locale.US, "%dx%d @ %.0f Hz, %d dpi", metrics.widthPixels,
            metrics.heightPixels, display.getRefreshRate(), metrics.densityDpi);
    }

    private static String version(Context context) {
        try {
            android.content.pm.PackageInfo info = context.getPackageManager()
                .getPackageInfo(context.getPackageName(), 0);
            return String.valueOf(info.versionName) + " (" + info.getLongVersionCode() + ")";
        } catch (android.content.pm.PackageManager.NameNotFoundException error) {
            return "unknown";
        }
    }

    /** Uptime, for the launcher's own "how long has this process been up" line. */
    public static String uptime() {
        long seconds = SystemClock.elapsedRealtime() / 1000;
        return String.format(Locale.US, "%dh %02dm", seconds / 3600, (seconds / 60) % 60);
    }
}
