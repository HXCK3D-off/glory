package com.victory.android;

import android.content.Context;

import java.io.File;
import java.io.FileInputStream;
import java.io.FileOutputStream;
import java.io.IOException;
import java.io.InputStream;
import java.nio.charset.StandardCharsets;
import java.util.Properties;

/**
 * Where the launcher's state lives.
 *
 * <p>Two kinds of state, two files, no third mechanism:
 *
 * <ul>
 *   <li>what the loader is told - {@code loader.env} and {@code loader.args}, the same
 *       two files the host and the loader already read;
 *   <li>what only the launcher cares about - {@code launcher.properties}: overlay
 *       switches, the gamepad layout, the last run's record.
 * </ul>
 */
public final class Store {

    private final Context context;
    /** The app's private files directory, which is {@code <data>/files}. */
    private final File root;
    /** {@code <files>/victory}, the directory the host calls VICTORY_DATA_DIR. */
    private final File victory;

    public Store(Context context) {
        this.context = context;
        this.root = context.getFilesDir();
        this.victory = new File(root, "victory");
    }

    public File victoryDir() {
        return victory;
    }

    public File envFile() {
        return new File(victory, "loader.env");
    }

    public File argsFile() {
        return new File(victory, "loader.args");
    }

    public File propertiesFile() {
        return new File(victory, "launcher.properties");
    }

    /** Where the host publishes its pipeline compile count, twice a second. */
    public File compileProgress() {
        return new File(victory, "compile-progress");
    }

    /** Where the title is looked for: {@code <files>/victory/title}. */
    public File titleDir() {
        return new File(victory, "title");
    }

    /**
     * Where a phone-local dump goes: {@code <external files>/victory/content}.
     *
     * <p>External rather than internal because the dump is 213.6 GB and has to be
     * pushed with {@code adb push}, which cannot write the app's private directory
     * without {@code run-as}. This is the app's own scoped-storage folder, so the
     * loader - same uid, same process - reads it with no permission at all. When the
     * phone has no external storage the internal directory is the only answer left.
     */
    public File contentDir() {
        File external = context.getExternalFilesDir(null);
        return new File(external != null ? external : root, "victory/content");
    }

    /** The folder a local run reads when the person has not named another one. */
    public String defaultContentDirectory() {
        return contentDir().getAbsolutePath();
    }

    public File titleExecutable() {
        return new File(titleDir(), "game_scarlett_master.exe");
    }

    /** Where a log exported from logcat is written. */
    public File exportedLog() {
        return new File(root, "victory-last-run.txt");
    }

    public File screenshot() {
        return new File(root, "victory-screenshot.png");
    }

    private void ensure() {
        if (!victory.isDirectory() && !victory.mkdirs()) {
            throw new IllegalStateException("cannot create " + victory);
        }
    }

    public String readEnv() {
        return read(envFile());
    }

    public String readArgs() {
        return read(argsFile());
    }

    public Settings load() {
        Settings settings = Settings.defaults(defaultContentDirectory());
        String env = readEnv();
        if (!env.isEmpty()) {
            settings.readEnvironment(env);
        }
        String args = readArgs();
        if (!args.isEmpty()) {
            settings.readArguments(args);
        }
        return settings;
    }

    /** Writes both files. Returns the two paths, for the caller to show. */
    public void save(Settings settings) throws IOException {
        ensure();
        write(envFile(), settings.environmentText());
        write(argsFile(), settings.argumentsText());
    }

    public Properties properties() {
        Properties properties = new Properties();
        if (propertiesFile().isFile()) {
            try (InputStream in = new FileInputStream(propertiesFile())) {
                properties.load(in);
            } catch (IOException ignored) {
                // A corrupt file reads as an empty one: the defaults are the safe state.
            }
        }
        return properties;
    }

    public void saveProperties(Properties properties) {
        ensure();
        try (FileOutputStream out = new FileOutputStream(propertiesFile())) {
            properties.store(out, "victory launcher: overlay and run state, not loader settings");
        } catch (IOException ignored) {
            // Nothing here is worth losing a run over.
        }
    }

    public static String read(File file) {
        if (!file.isFile()) {
            return "";
        }
        try (InputStream in = new FileInputStream(file)) {
            byte[] buffer = new byte[(int) Math.min(file.length(), 1 << 20)];
            int read = 0;
            while (read < buffer.length) {
                int step = in.read(buffer, read, buffer.length - read);
                if (step <= 0) {
                    break;
                }
                read += step;
            }
            return new String(buffer, 0, read, StandardCharsets.UTF_8);
        } catch (IOException error) {
            return "";
        }
    }

    public static void write(File file, String text) throws IOException {
        File parent = file.getParentFile();
        if (parent != null && !parent.isDirectory() && !parent.mkdirs()) {
            throw new IOException("cannot create " + parent);
        }
        try (FileOutputStream out = new FileOutputStream(file)) {
            out.write(text.getBytes(StandardCharsets.UTF_8));
        }
    }
}
