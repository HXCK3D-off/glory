package com.victory.android;

import android.app.Activity;
import android.content.ClipData;
import android.content.ClipboardManager;
import android.content.Context;
import android.content.Intent;
import android.graphics.Bitmap;
import android.graphics.Canvas;
import android.graphics.Typeface;
import android.net.Uri;
import android.os.Bundle;
import android.os.Handler;
import android.os.Looper;
import android.text.InputType;
import android.util.Log;
import android.view.Gravity;
import android.view.View;
import android.view.ViewGroup;
import android.widget.EditText;
import android.widget.ImageView;
import android.widget.LinearLayout;
import android.widget.ScrollView;
import android.widget.TextView;
import android.widget.Toast;

import java.io.File;
import java.io.FileOutputStream;
import java.io.IOException;
import java.net.InetSocketAddress;
import java.net.Socket;
import java.util.ArrayList;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;
import java.util.Properties;
import java.util.function.Consumer;

/**
 * The launcher: everything in front of the title that is not the title.
 *
 * <p>It owns five screens, and each one has a single job. Play starts a run and
 * shows what the last one did. Settings writes what the loader is told, through the
 * two files the host already reads. Overlay decides what floats above the title and
 * where. Tools writes down what happened, so a bad run can be read later. Status
 * says how far the port has got, in the port's own numbers.
 *
 * <p>The hard rule for all of it: nothing here is on the frame path. A setting is a
 * file, the HUD is a separate window sampled at two hertz, and the one call into the
 * host reads counters it already keeps.
 *
 * <p>Each card is one method, and every screen is a list of cards. A value that can
 * change while the screen is up registers a refresher with {@link #onLive}; the ticker
 * runs them once a second and the tab change throws them away, so nothing updates a
 * view that is no longer on screen.
 */
public final class LauncherActivity extends Activity {

    /**
     * Starts the same run the Play control starts, for a script that cannot tap.
     *
     * <p>A tap is a coordinate, and a coordinate is a position in a layout that moves
     * whenever the UI is redesigned: the 2026-12-15 redesign moved Play and four run
     * scripts went silent, leaving the launcher up and the window with nothing in it.
     * An action survives that, because it names the work and not the pixel.
     */
    public static final String ACTION_LAUNCH = "com.victory.android.LAUNCH";

    /** What a script greps to learn what the action did. */
    public static final String TAG = "victory-launcher";

    private static final String TAB_PLAY = "play";
    private static final String TAB_SETTINGS = "settings";
    private static final String TAB_OVERLAY = "overlay";
    private static final String TAB_TOOLS = "tools";
    private static final String TAB_STATUS = "status";

    private final Handler ticker = new Handler(Looper.getMainLooper());
    private final Meters meters = new Meters();
    /** Everything the showing tab wants re-read once a second; cleared when it changes. */
    private final List<Runnable> live = new ArrayList<>();
    private final Map<String, Ui.Tab> tabs = new LinkedHashMap<>();

    private Store store;
    private Settings settings;
    private LastRun lastRun;
    private Progress progress;
    private Meters.Sample sample = new Meters.Sample();

    private LinearLayout content;
    private Ui.Pill pill;
    private LinearLayout bar;
    private String tab = TAB_PLAY;
    private boolean launchedGame;

    private final Runnable tickerTick = new Runnable() {
        @Override
        public void run() {
            sample = meters.sample();
            updatePill();
            for (Runnable update : live) {
                update.run();
            }
            ticker.postDelayed(this, 1000);
        }
    };

    @Override
    protected void onCreate(Bundle savedInstanceState) {
        super.onCreate(savedInstanceState);
        store = new Store(this);
        lastRun = new LastRun(store);
        progress = Progress.load(this);
        reset();
        buildShell();
        // Only a fresh start acts on the intent. A restored activity carries the intent it
        // was created with, and the system can recreate a backgrounded launcher at any
        // time: replaying the action there would start a run nobody asked for and overwrite
        // the record of the run that just finished. A new request arrives at onNewIntent.
        if (savedInstanceState == null) {
            handleLaunchAction();
        }
    }

    @Override
    protected void onResume() {
        super.onResume();
        if (launchedGame) {
            launchedGame = false;
            // The ending is written by the game activity itself, and only when it was
            // really destroyed: a person who went home and came back through the
            // launcher still has a title running behind it, and the HUD must survive
            // that. Only a finished run stops the watching.
            if (!"running".equals(store.properties().getProperty("run.state"))) {
                stopService(OverlayService.stopIntent(this));
            }
            reset();
            setTab(tab);
        }
        ticker.removeCallbacks(tickerTick);
        ticker.post(tickerTick);
    }

    @Override
    protected void onPause() {
        super.onPause();
        ticker.removeCallbacks(tickerTick);
    }

    @Override
    protected void onDestroy() {
        ticker.removeCallbacksAndMessages(null);
        super.onDestroy();
    }

    /**
     * The launcher is single-task, so a script that sends the action to an app already
     * in memory arrives here instead of at {@code onCreate}, and must still start a run.
     */
    @Override
    protected void onNewIntent(Intent intent) {
        super.onNewIntent(intent);
        setIntent(intent);
        handleLaunchAction();
    }

    /**
     * Starts a run when the intent that brought the launcher up asks for one.
     *
     * <p>It routes through {@link #play()} and not around it: the record the run leaves,
     * the overlay it starts and the guard on the title are the button's, and a scripted
     * launch that skipped them would measure a different app than the person's.
     *
     * <p>A launcher reopened from Recents carries its original intent, action and all, so
     * that flag is refused here too: coming back to the screen is not asking for a run.
     */
    private void handleLaunchAction() {
        Intent intent = getIntent();
        if (intent == null || !ACTION_LAUNCH.equals(intent.getAction())
            || (intent.getFlags() & Intent.FLAG_ACTIVITY_LAUNCHED_FROM_HISTORY) != 0) {
            return;
        }
        setTab(TAB_PLAY);
        Log.i(TAG, "launch: the action was sent, starting the run");
        play();
    }

    private void reset() {
        settings = store.load();
    }

    // ---- shell ---------------------------------------------------------

    private void buildShell() {
        LinearLayout column = new LinearLayout(this);
        column.setOrientation(LinearLayout.VERTICAL);
        column.setBackground(Ui.ground(this));

        int pad = Ui.dp(this, 18);
        LinearLayout header = new LinearLayout(this);
        header.setOrientation(LinearLayout.HORIZONTAL);
        header.setGravity(Gravity.CENTER_VERTICAL);
        header.setPadding(pad, Ui.dp(this, 18), pad, Ui.dp(this, 10));
        // The lockup is the identity: the emblem and the wordmark in one vector, the same
        // mark the app icon is built from.
        ImageView lockup = new ImageView(this);
        lockup.setImageResource(R.drawable.glory_lockup);
        lockup.setAdjustViewBounds(true);
        lockup.setScaleType(ImageView.ScaleType.FIT_START);
        header.addView(lockup, new LinearLayout.LayoutParams(Ui.dp(this, 104),
            Ui.dp(this, 45)));
        header.addView(new View(this), new LinearLayout.LayoutParams(0, 0, 1f));
        pill = Ui.pill(this, "idle", Ui.DIM);
        header.addView(pill);
        column.addView(header);

        ScrollView scroller = new ScrollView(this);
        scroller.setFillViewport(true);
        scroller.setClipToPadding(false);
        content = new LinearLayout(this);
        content.setOrientation(LinearLayout.VERTICAL);
        scroller.addView(content, new ScrollView.LayoutParams(
            ViewGroup.LayoutParams.MATCH_PARENT, ViewGroup.LayoutParams.WRAP_CONTENT));
        column.addView(scroller, new LinearLayout.LayoutParams(
            ViewGroup.LayoutParams.MATCH_PARENT, 0, 1f));

        bar = new LinearLayout(this);
        bar.setOrientation(LinearLayout.HORIZONTAL);
        bar.setBackgroundColor(Ui.BACKGROUND);
        bar.setPadding(0, Ui.dp(this, 2), 0, Ui.dp(this, 6));
        addTab(TAB_PLAY, Ui.Icon.Kind.PLAY, "Play");
        addTab(TAB_SETTINGS, Ui.Icon.Kind.SETTINGS, "Settings");
        addTab(TAB_OVERLAY, Ui.Icon.Kind.OVERLAY, "Overlay");
        addTab(TAB_TOOLS, Ui.Icon.Kind.TOOLS, "Tools");
        addTab(TAB_STATUS, Ui.Icon.Kind.STATUS, "Status");
        column.addView(bar);

        // The window is edge to edge on the newer releases, so the bars' heights come
        // from the insets rather than from a guess: the header keeps its own padding
        // and adds the status bar's, the tab bar does the same with the navigation bar.
        column.setOnApplyWindowInsetsListener((view, insets) -> {
            android.graphics.Insets system = insets.getInsets(
                android.view.WindowInsets.Type.systemBars()
                    | android.view.WindowInsets.Type.displayCutout());
            header.setPadding(pad, Ui.dp(this, 18) + system.top, pad, Ui.dp(this, 10));
            bar.setPadding(0, Ui.dp(this, 2), 0, Ui.dp(this, 6) + system.bottom);
            return insets;
        });

        setContentView(column);
        setTab(TAB_PLAY);
    }

    private void addTab(String key, Ui.Icon.Kind kind, String label) {
        Ui.Tab item = new Ui.Tab(this, kind, label);
        item.setOnClickListener(view -> setTab(key));
        tabs.put(key, item);
        bar.addView(item, new LinearLayout.LayoutParams(0,
            ViewGroup.LayoutParams.WRAP_CONTENT, 1f));
    }

    private void setTab(String key) {
        tab = key;
        live.clear();
        for (Map.Entry<String, Ui.Tab> entry : tabs.entrySet()) {
            entry.getValue().active(entry.getKey().equals(key));
        }
        View screen = switch (key) {
            case TAB_SETTINGS -> buildSettings();
            case TAB_OVERLAY -> buildOverlay();
            case TAB_TOOLS -> buildTools();
            case TAB_STATUS -> buildStatus();
            default -> buildPlay();
        };
        content.removeAllViews();
        content.addView(screen, new LinearLayout.LayoutParams(
            ViewGroup.LayoutParams.MATCH_PARENT, ViewGroup.LayoutParams.WRAP_CONTENT));
        sample = meters.sample();
        updatePill();
        for (Runnable update : live) {
            update.run();
        }
    }

    private void rebuild() {
        setTab(tab);
    }

    /** Registers a refresher for the showing tab and runs it once, so it is never blank. */
    private void onLive(Runnable update) {
        live.add(update);
        update.run();
    }

    private void updatePill() {
        if (pill == null) {
            return;
        }
        long presents = sample.framesAvailable ? sample.presents : 0;
        long age = sample.framesAvailable && Native.available() ? sample.presentAgeMillis : -1;
        Figures.PortState state = Figures.portState(presents, age);
        pill.set(state.word(), stateColour(state));
    }

    private static int stateColour(Figures.PortState state) {
        return switch (state) {
            case RUNNING -> Ui.ACCENT;
            case STALLED -> Ui.WARN;
            default -> Ui.DIM;
        };
    }

    private void toast(String message) {
        Toast.makeText(this, message, Toast.LENGTH_LONG).show();
    }

    // ---- Play ----------------------------------------------------------

    private View buildPlay() {
        LinearLayout screen = Ui.screen(this);
        screen.addView(runCard());
        screen.addView(beforePlayCard());
        screen.addView(lastRunCard());
        screen.addView(buildCard());
        return screen;
    }

    private View runCard() {
        LinearLayout card = Ui.accentCard(this, "Run");
        card.addView(Ui.chips(this, settings.profile().shortLabel, settings.resolutionLabel(),
            settings.usesTunnel() ? ":" + settings.tunnelPort() + " stream" : "on-device"));
        File title = store.titleExecutable();
        boolean ready = title.isFile();
        TextView play = Ui.primaryButton(this, ready ? "\u25B8  Play" : "Title missing",
            view -> play());
        // A disabled view still looks green: say it is not the action right now.
        play.setEnabled(ready);
        play.setAlpha(ready ? 1f : 0.45f);
        card.addView(play);
        TextView note = Ui.caption(this,
            "Runs in-process via FEXCore & Vulkan. HUD samples 2x/sec.");
        note.setGravity(Gravity.CENTER);
        card.addView(note, new LinearLayout.LayoutParams(
            ViewGroup.LayoutParams.MATCH_PARENT, ViewGroup.LayoutParams.WRAP_CONTENT));
        if (!ready) {
            card.addView(Ui.body(this, "The title goes at " + title.getAbsolutePath()
                + ". Push it once with adb and it stays across runs.", Ui.WARN));
        }
        return card;
    }

    private View beforePlayCard() {
        LinearLayout card = Ui.card(this, "Before play");
        // The load is the one thing worth a row before a run has started, and only while it
        // is happening: absent the rest of the time rather than a zero that never moves.
        Ui.Row compiling = Ui.row(this, Ui.ACCENT, "Compiling pipelines", "", Ui.TEXT);
        compiling.setVisibility(View.GONE);
        card.addView(compiling);
        onLive(() -> {
            CompileProgress progress = CompileProgress.read(store.compileProgress(),
                System.currentTimeMillis(), CompileProgress.STALE_MS);
            if (progress.compiling()) {
                compiling.setVisibility(View.VISIBLE);
                compiling.value(progress.count().isEmpty() ? "compiling" : progress.count(),
                    Ui.ACCENT);
            } else {
                compiling.setVisibility(View.GONE);
            }
        });
        File title = store.titleExecutable();
        boolean ready = title.isFile();
        card.addView(Ui.row(this, ready ? Ui.ACCENT : Ui.BAD, "Title",
            ready ? Util.bytes(title.length()) : "missing", ready ? Ui.ACCENT : Ui.BAD));
        boolean permission = Diagnostics.overlayPermission(this);
        card.addView(Ui.row(this, permission ? Ui.ACCENT : Ui.WARN, "Overlay window",
            permission ? "permitted" : "not permitted", permission ? Ui.ACCENT : Ui.WARN));
        if (settings.usesTunnel()) {
            Ui.Row tunnel = Ui.row(this, Ui.DIM, "Tunnel " + settings.tunnelHost() + ":"
                + settings.tunnelPort(), "checking", Ui.DIM);
            card.addView(tunnel);
            probeTunnel(tunnel);
        } else {
            card.addView(Ui.row(this, Ui.DIM, "Content", settings.contentDirectory().isEmpty()
                ? "loader default" : settings.contentDirectory(), Ui.TEXT));
        }
        card.addView(Ui.row(this, settings.safeMode() ? Ui.WARN : Ui.FAINT, "Safe mode",
            settings.safeMode() ? "on" : "off", settings.safeMode() ? Ui.WARN : Ui.TEXT));
        boolean hud = hudEnabled();
        card.addView(Ui.row(this, hud ? Ui.ACCENT : Ui.FAINT, "HUD",
            hud ? "on, " + HudLayout.load(store.properties()).corner().label : "off",
            Ui.TEXT).end());
        return card;
    }

    private View lastRunCard() {
        LastRun.Record record = lastRun.read();
        LinearLayout card = record.present
            ? Ui.warningCard(this, "Last run")
            : Ui.card(this, "Last run");
        int colour = record.present && record.endedWithoutStop ? Ui.WARN : Ui.DIM;
        card.addView(Ui.mono(this, record.describe(), 13, colour));
        if (record.present) {
            TextView forget = Ui.outlineButton(this, "Forget this record", view -> {
                lastRun.forget();
                rebuild();
            });
            LinearLayout.LayoutParams params = new LinearLayout.LayoutParams(
                ViewGroup.LayoutParams.WRAP_CONTENT, ViewGroup.LayoutParams.WRAP_CONTENT);
            params.topMargin = Ui.dp(this, 12);
            card.addView(forget, params);
        }
        return card;
    }

    private View buildCard() {
        LinearLayout card = Ui.card(this, "This build");
        card.addView(Ui.line(this, "Build", BuildConfig.BUILD_STAMP, Ui.TEXT));
        card.addView(Ui.line(this, "Process up", Diagnostics.uptime(), Ui.TEXT));
        card.addView(Ui.line(this, "Host library", Native.available() ? "loaded" : "not loaded",
            Native.available() ? Ui.ACCENT : Ui.DIM));
        return card;
    }

    /** Asks the loopback port whether anything answers, off the UI thread. */
    private void probeTunnel(Ui.Row row) {
        String host = settings.tunnelHost();
        int port = settings.tunnelPort();
        new Thread(() -> {
            boolean open;
            try (Socket socket = new Socket()) {
                socket.connect(new InetSocketAddress(host, port), 400);
                open = true;
            } catch (IOException error) {
                open = false;
            }
            boolean answer = open;
            runOnUiThread(() -> row.dot(answer ? Ui.ACCENT : Ui.WARN)
                .value(answer ? "listening" : "offline", answer ? Ui.ACCENT : Ui.WARN));
        }, "tunnel-probe").start();
    }

    private void play() {
        File title = store.titleExecutable();
        if (!title.isFile()) {
            Log.w(TAG, "launch: no title at " + title.getAbsolutePath());
            toast("No title at " + title.getAbsolutePath());
            return;
        }
        Log.i(TAG, "launch: title " + title.length() + " bytes at " + title.getAbsolutePath()
            + ", starting GameActivity");
        lastRun.started();
        if (!settings.safeMode() && overlayEnabled() && Diagnostics.overlayPermission(this)) {
            startService(OverlayService.startIntent(this));
        }
        launchedGame = true;
        startActivity(new Intent(this, GameActivity.class));
    }

    private boolean overlayEnabled() {
        return Boolean.parseBoolean(store.properties().getProperty("overlay.enabled", "true"));
    }

    private boolean hudEnabled() {
        return Boolean.parseBoolean(store.properties().getProperty("hud.enabled", "true"));
    }

    /** The frame the title last presented, or why that is not known yet. */
    private String titleExtent() {
        if (!Native.available()) {
            return "unknown: the host library did not load";
        }
        long width = Native.presentWidth();
        long height = Native.presentHeight();
        if (width <= 0 || height <= 0) {
            return "not yet presented";
        }
        return width + "x" + height;
    }

    // ---- Settings ------------------------------------------------------

    private View buildSettings() {
        LinearLayout screen = Ui.screen(this);
        screen.addView(fileSourceCard());
        screen.addView(consoleCard());
        screen.addView(resolutionCard());
        screen.addView(safeModeCard());
        screen.addView(filesCard());
        return screen;
    }

    private View fileSourceCard() {
        LinearLayout card = Ui.card(this, "File source");
        card.addView(Ui.subsection(this, "Where title files come from"));
        Settings.Streaming[] modes = Settings.Streaming.values();
        String[] labels = new String[modes.length];
        for (int index = 0; index < modes.length; index++) {
            labels[index] = modes[index].label;
        }
        card.addView(Ui.segmented(this, labels, settings.streaming().ordinal(), 3, true,
            index -> change(() -> settings.setStreaming(Settings.Streaming.values()[index]))));
        card.addView(Ui.caption(this, switch (settings.streaming()) {
            case LOCAL -> "Read from the phone's own files. Nothing else needs to run.";
            case STREAM -> "Reads via adb tunnel: adb reverse tcp:" + settings.tunnelPort()
                + " tcp:" + settings.tunnelPort();
            case FALLBACK -> "Local files first, then the tunnel for anything missing.";
        }));

        LinearLayout endpoint = new LinearLayout(this);
        endpoint.setOrientation(LinearLayout.HORIZONTAL);
        endpoint.setGravity(Gravity.CENTER_VERTICAL);
        endpoint.setPadding(0, Ui.dp(this, 12), 0, 0);
        EditText host = field(settings.tunnelHost(), InputType.TYPE_CLASS_TEXT);
        endpoint.addView(host, new LinearLayout.LayoutParams(0,
            ViewGroup.LayoutParams.WRAP_CONTENT, 1.3f));
        EditText port = field(Integer.toString(settings.tunnelPort()), InputType.TYPE_CLASS_NUMBER);
        LinearLayout.LayoutParams portParams = new LinearLayout.LayoutParams(0,
            ViewGroup.LayoutParams.WRAP_CONTENT, 0.8f);
        portParams.leftMargin = Ui.dp(this, 8);
        endpoint.addView(port, portParams);
        TextView apply = Ui.solidButton(this, "Apply", view -> change(() -> {
            settings.setTunnelHost(host.getText().toString());
            try {
                settings.setTunnelPort(Integer.parseInt(port.getText().toString().trim()));
            } catch (NumberFormatException ignored) {
                // A port that is not a number is left as it was, and the field shows it.
            }
        }));
        LinearLayout.LayoutParams applyParams = new LinearLayout.LayoutParams(
            ViewGroup.LayoutParams.WRAP_CONTENT, ViewGroup.LayoutParams.WRAP_CONTENT);
        applyParams.leftMargin = Ui.dp(this, 8);
        endpoint.addView(apply, applyParams);
        card.addView(endpoint);

        card.addView(Ui.divider(this));
        card.addView(Ui.line(this, "Content root", settings.contentDirectory().isEmpty()
            ? "loader default" : settings.contentDirectory(), Ui.TEXT));
        return card;
    }

    private View consoleCard() {
        LinearLayout card = Ui.card(this, "Reported console");
        card.addView(Ui.segmented(this, new String[]{"Unset", "Series X", "Series S"},
            settings.consoleReported() ? settings.profile().ordinal() + 1 : 0, 3, true,
            index -> change(() -> {
                if (index == 0) {
                    settings.setConsoleReported(false);
                } else {
                    settings.setProfile(Settings.Profile.values()[index - 1]);
                }
            })));

        Settings.Profile profile = settings.profile();
        card.addView(Ui.line(this, "Title memory",
            Util.bytes(profile.titleLimitBytes) + (settings.consoleReported() ? "" : " (default)"),
            Ui.ACCENT));
        Ui.Bar bar = Ui.bar(this);
        bar.percent(Math.round(Figures.memoryFraction(profile.titleMemoryBytes,
            profile.titleLimitBytes) * 100));
        card.addView(bar);
        card.addView(memoryLegend(profile));
        card.addView(Ui.caption(this,
            "Unset writes no GDK_CONSOLE; loader default applies to "
                + "XMemGetWorkingSetStatistics & GlobalMemoryStatusEx."));
        return card;
    }

    /** The two ranges a console's title memory is split into, under the bar. */
    private View memoryLegend(Settings.Profile profile) {
        LinearLayout legend = new LinearLayout(this);
        legend.setOrientation(LinearLayout.HORIZONTAL);
        legend.setGravity(Gravity.CENTER_VERTICAL);
        legend.setPadding(0, Ui.dp(this, 10), 0, 0);
        legend.addView(Ui.dot(this, Ui.ACCENT));
        legend.addView(legendText(Util.bytes(profile.titleMemoryBytes) + " GPU-Optimal"));
        long standard = profile.titleLimitBytes - profile.titleMemoryBytes;
        if (standard > 0) {
            legend.addView(Ui.dot(this, Ui.FAINT));
            legend.addView(legendText(Util.bytes(standard) + " Standard"));
        }
        return legend;
    }

    private TextView legendText(String text) {
        TextView view = Ui.text(this, text, 12, Ui.DIM);
        LinearLayout.LayoutParams params = new LinearLayout.LayoutParams(
            ViewGroup.LayoutParams.WRAP_CONTENT, ViewGroup.LayoutParams.WRAP_CONTENT);
        params.leftMargin = Ui.dp(this, 6);
        params.rightMargin = Ui.dp(this, 14);
        view.setLayoutParams(params);
        return view;
    }

    private View resolutionCard() {
        LinearLayout card = Ui.card(this, "Reported resolution");
        String[] labels = new String[Settings.RESOLUTIONS.length];
        int selected = 0;
        for (int index = 0; index < Settings.RESOLUTIONS.length; index++) {
            int width = Settings.RESOLUTIONS[index][0];
            int height = Settings.RESOLUTIONS[index][1];
            labels[index] = width + "x" + height;
            if (width == settings.width() && height == settings.height()) {
                selected = index;
            }
        }
        card.addView(Ui.segmented(this, labels, selected, 3, false, index -> change(() ->
            settings.setResolution(Settings.RESOLUTIONS[index][0], Settings.RESOLUTIONS[index][1]))));
        card.addView(Ui.line(this, "Title's frame", titleExtent(),
            Native.available() ? Ui.TEXT : Ui.DIM));
        card.addView(Ui.caption(this,
            "GDK_RESOLUTION is written and nothing in the loader reads it: the title chooses "
                + "its own swap chain, so this changes nothing about what it draws. The line "
                + "above is the frame the title actually presented, read from the host; if the "
                + "two disagree, the title's is the real one."));
        return card;
    }

    private View safeModeCard() {
        LinearLayout card = Ui.card(this, "Safe mode");
        card.addView(Ui.toggle(this, "Start without overlays",
            "No HUD, no overlay service, and GDK_SAFE_MODE=1 in loader.env. "
                + "Loader diagnostics that are already in the file are left alone.",
            settings.safeMode(), (button, checked) ->
                change(() -> settings.setSafeMode(checked))));
        return card;
    }

    private View filesCard() {
        LinearLayout card = Ui.card(this, "Files the loader reads");
        card.addView(Ui.mono(this, store.envFile().getAbsolutePath(), 12, Ui.DIM));
        card.addView(Ui.mono(this, store.argsFile().getAbsolutePath(), 12, Ui.DIM));
        card.addView(Ui.divider(this));
        card.addView(Ui.mono(this, settings.environmentText(), 12, Ui.TEXT));
        card.addView(Ui.mono(this, settings.argumentsText(), 12, Ui.TEXT));
        TextView reset = Ui.outlineButton(this, "Reset to defaults", view -> {
            settings = Settings.defaults();
            save();
            rebuild();
        });
        LinearLayout.LayoutParams params = new LinearLayout.LayoutParams(
            ViewGroup.LayoutParams.WRAP_CONTENT, ViewGroup.LayoutParams.WRAP_CONTENT);
        params.topMargin = Ui.dp(this, 14);
        card.addView(reset, params);
        return card;
    }

    private EditText field(String value, int inputType) {
        EditText field = new EditText(this);
        field.setText(value);
        field.setTextSize(14);
        field.setTextColor(Ui.TEXT);
        field.setTypeface(Typeface.MONOSPACE);
        field.setInputType(inputType);
        field.setSingleLine(true);
        field.setBackground(Ui.rounded(this, Ui.CARD_HIGH, Ui.STROKE, 12));
        field.setPadding(Ui.dp(this, 14), Ui.dp(this, 11), Ui.dp(this, 14), Ui.dp(this, 11));
        return field;
    }

    /** Applies a change to the model, writes both files, and re-renders the tab. */
    private void change(Runnable mutation) {
        mutation.run();
        save();
        rebuild();
    }

    private void save() {
        try {
            store.save(settings);
        } catch (IOException error) {
            toast("Could not write the loader files: " + error.getMessage());
        }
    }

    private void saveProperties(Properties properties) {
        store.saveProperties(properties);
    }

    // ---- Overlay -------------------------------------------------------

    private View buildOverlay() {
        LinearLayout screen = Ui.screen(this);
        if (!Diagnostics.overlayPermission(this)) {
            screen.addView(permissionCard());
        }
        screen.addView(hudPreview());
        screen.addView(watchingCard());
        screen.addView(positionCard());
        screen.addView(rowsCard());
        return screen;
    }

    private View permissionCard() {
        LinearLayout card = Ui.warningCard(this, null);
        LinearLayout row = new LinearLayout(this);
        row.setOrientation(LinearLayout.HORIZONTAL);
        row.setGravity(Gravity.CENTER_VERTICAL);
        LinearLayout words = new LinearLayout(this);
        words.setOrientation(LinearLayout.VERTICAL);
        words.addView(Ui.warningSection(this, "Permission"));
        words.addView(Ui.text(this,
            "Overlay permission required to draw HUD above title.", 14, Ui.WARN));
        row.addView(words, new LinearLayout.LayoutParams(0,
            ViewGroup.LayoutParams.WRAP_CONTENT, 1f));
        TextView grant = Ui.outlineButton(this, "Grant permission",
            view -> openOverlaySettings());
        LinearLayout.LayoutParams params = new LinearLayout.LayoutParams(
            ViewGroup.LayoutParams.WRAP_CONTENT, ViewGroup.LayoutParams.WRAP_CONTENT);
        params.leftMargin = Ui.dp(this, 12);
        row.addView(grant, params);
        card.addView(row);
        return card;
    }

    /**
     * What the HUD would show, drawn in the launcher. The lines are the overlay's own,
     * from the same layout object and the same sample, so the preview cannot promise a
     * row the floating panel does not draw.
     */
    private View hudPreview() {
        LinearLayout column = new LinearLayout(this);
        column.setOrientation(LinearLayout.VERTICAL);
        column.addView(Ui.section(this, "HUD preview"));
        LinearLayout box = new LinearLayout(this);
        box.setOrientation(LinearLayout.VERTICAL);
        box.setBackground(Ui.rounded(this, 0x00000000, Ui.STROKE, 18));
        box.setPadding(Ui.dp(this, 16), Ui.dp(this, 14), Ui.dp(this, 16), Ui.dp(this, 16));
        box.setMinimumHeight(Ui.dp(this, 120));
        LinearLayout.LayoutParams boxParams = new LinearLayout.LayoutParams(
            ViewGroup.LayoutParams.MATCH_PARENT, ViewGroup.LayoutParams.WRAP_CONTENT);
        boxParams.bottomMargin = Ui.dp(this, 14);
        column.addView(box, boxParams);
        TextView lines = Ui.mono(this, "", 12, Ui.ACCENT);
        lines.setLineSpacing(Ui.dp(this, 4), 1f);
        box.addView(lines);
        onLive(() -> {
            if (!hudEnabled()) {
                lines.setText("The HUD is off.");
                lines.setTextColor(Ui.DIM);
                return;
            }
            HudLayout layout = HudLayout.load(store.properties());
            List<String> rows = layout.lines(sample);
            String stall = HudLayout.stall(sample.presentAgeMillis, sample.presents);
            String text = String.join("\n", rows);
            if (stall != null) {
                text = text + "\nstall " + stall;
            }
            lines.setText(text);
            lines.setTextColor(Ui.ACCENT);
        });
        return column;
    }

    private View watchingCard() {
        Properties properties = store.properties();
        LinearLayout card = Ui.card(this, "Watching a run");
        card.addView(Ui.toggle(this, "Record every run",
            "Starts with the game and keeps the frame count and any stall, which is what "
                + "the last-run panel shows.",
            Boolean.parseBoolean(properties.getProperty("overlay.enabled", "true")),
            (button, checked) -> writeProperty("overlay.enabled", Boolean.toString(checked))));
        card.addView(Ui.toggle(this, "Show the HUD",
            "A floating panel above the title, sampled twice a second.",
            Boolean.parseBoolean(properties.getProperty("hud.enabled", "true")),
            (button, checked) -> {
                writeProperty("hud.enabled", Boolean.toString(checked));
                rebuild();
            }));
        return card;
    }

    private View positionCard() {
        HudLayout layout = HudLayout.load(store.properties());
        LinearLayout card = Ui.card(this, "HUD position & size");
        HudLayout.Corner[] corners = HudLayout.Corner.values();
        String[] labels = new String[corners.length];
        for (int index = 0; index < corners.length; index++) {
            labels[index] = cornerName(corners[index]);
        }
        card.addView(Ui.segmented(this, labels, layout.corner().ordinal(), 2, false,
            index -> writeLayout(edited -> edited.setCorner(corners[index]))));

        HudLayout.Scale[] scales = HudLayout.Scale.values();
        String[] sizes = new String[scales.length];
        for (int index = 0; index < scales.length; index++) {
            sizes[index] = scaleName(scales[index]);
        }
        LinearLayout sizeRow = Ui.segmented(this, sizes, layout.scale().ordinal(), 3, false,
            index -> writeLayout(edited -> edited.setScale(scales[index])));
        sizeRow.setPadding(0, Ui.dp(this, 8), 0, 0);
        card.addView(sizeRow);
        return card;
    }

    private static String cornerName(HudLayout.Corner corner) {
        return switch (corner) {
            case TOP_START -> "Top Left";
            case TOP_END -> "Top Right";
            case BOTTOM_START -> "Bottom Left";
            case BOTTOM_END -> "Bottom Right";
        };
    }

    private static String scaleName(HudLayout.Scale scale) {
        return switch (scale) {
            case SMALL -> "Small";
            case MEDIUM -> "Medium";
            case LARGE -> "Large";
        };
    }

    private View rowsCard() {
        LinearLayout card = Ui.card(this, "What it shows");
        for (HudLayout.Row row : HudLayout.Row.values()) {
            HudLayout current = HudLayout.load(store.properties());
            card.addView(Ui.toggle(this, rowName(row), row.explanation, current.shows(row),
                (button, checked) -> writeLayout(edited -> edited.setShown(row, checked))));
        }
        card.addView(Ui.caption(this,
            "Every row is something the phone answers for. There is no GPU percentage when "
                + "the driver publishes no busy counter, and no latency row at all: input does "
                + "not reach the title yet, so a latency number would be invented."));
        card.addView(Ui.caption(this,
            "A stall line appears under the measurements by itself when the title stops "
                + "presenting; it is not a row and cannot be switched off."));
        return card;
    }

    private static String rowName(HudLayout.Row row) {
        return switch (row) {
            case FPS -> "Frames per second";
            case FRAME -> "Time per frame";
            case JITTER -> "Worst present gap";
            case GPU -> "GPU busy";
            case RAM -> "Phone memory in use";
            case CPU -> "CPU busy";
            case PRESENTS -> "Frames presented";
        };
    }

    /** Reads the layout, lets the caller change it, writes it back, and redraws. */
    private void writeLayout(Consumer<HudLayout> mutation) {
        HudLayout layout = HudLayout.load(store.properties());
        mutation.accept(layout);
        Properties properties = store.properties();
        layout.save(properties);
        saveProperties(properties);
        rebuild();
    }

    private void writeProperty(String key, String value) {
        Properties properties = store.properties();
        properties.setProperty(key, value);
        saveProperties(properties);
    }

    private void openOverlaySettings() {
        Intent intent = new Intent(android.provider.Settings.ACTION_MANAGE_OVERLAY_PERMISSION,
            Uri.parse("package:" + getPackageName()));
        try {
            startActivity(intent);
        } catch (android.content.ActivityNotFoundException error) {
            toast("This device has no overlay permission screen");
        }
    }

    // ---- Tools ---------------------------------------------------------

    private View buildTools() {
        LinearLayout screen = Ui.screen(this);
        screen.addView(reportCard());
        screen.addView(screenshotCard());
        screen.addView(logCard());
        screen.addView(resetCard());
        return screen;
    }

    private View reportCard() {
        LinearLayout card = Ui.card(this, "Report");
        card.addView(Ui.body(this,
            "Writes everything this app can see, the two loader files and the last run, plus "
                + "the log lines it is allowed to read, to one text file.", Ui.DIM));
        TextView export = Ui.primaryButton(this, "Export report", view -> export());
        card.addView(export);
        return card;
    }

    private View screenshotCard() {
        LinearLayout card = Ui.card(this, "Screenshot");
        card.addView(Ui.body(this,
            "Saves the launcher's own window as a PNG. The title's surface is not reachable "
                + "from here without a screen-capture session, which this app does not open, "
                + "so this is a capture of the launcher and not of a frame.", Ui.DIM));
        TextView capture = Ui.outlineButton(this, "Capture this screen", view -> capture());
        LinearLayout.LayoutParams params = new LinearLayout.LayoutParams(
            ViewGroup.LayoutParams.WRAP_CONTENT, ViewGroup.LayoutParams.WRAP_CONTENT);
        params.topMargin = Ui.dp(this, 12);
        card.addView(capture, params);
        return card;
    }

    private View logCard() {
        LinearLayout card = Ui.card(this, "The title's log");
        card.addView(Ui.body(this,
            "The loader and the title log to logcat from this process. An app can read its "
                + "own lines without a permission; the export includes them. To read "
                + "everything, grant READ_LOGS once:", Ui.DIM));
        String command = "adb shell pm grant " + getPackageName()
            + " android.permission.READ_LOGS";
        card.addView(Ui.mono(this, command, 12, Ui.TEXT));
        TextView copy = Ui.outlineButton(this, "Copy", view -> copy(command, "Command copied"));
        LinearLayout.LayoutParams params = new LinearLayout.LayoutParams(
            ViewGroup.LayoutParams.WRAP_CONTENT, ViewGroup.LayoutParams.WRAP_CONTENT);
        params.topMargin = Ui.dp(this, 12);
        card.addView(copy, params);
        return card;
    }

    private View resetCard() {
        LinearLayout card = Ui.card(this, "Reset");
        TextView forget = Ui.outlineButton(this, "Forget the last run", view -> {
            lastRun.forget();
            toast("The last run is forgotten");
            rebuild();
        });
        card.addView(forget);
        card.addView(Ui.caption(this,
            "Settings are reset on the Settings tab. Resetting does not touch the title or "
                + "the tunnel."));
        return card;
    }

    private void export() {
        toast("Writing the report...");
        new Thread(() -> {
            String[] error = new String[1];
            File file = Diagnostics.export(this, store, error);
            runOnUiThread(() -> {
                if (file == null) {
                    toast(error[0] == null ? "The report could not be written" : error[0]);
                } else {
                    toast("Report written to " + file.getAbsolutePath());
                    copy(file.getAbsolutePath(), "Path copied");
                }
            });
        }, "export-report").start();
    }

    private void capture() {
        try {
            View root = getWindow().getDecorView();
            if (root.getWidth() <= 0 || root.getHeight() <= 0) {
                toast("Nothing has been laid out yet");
                return;
            }
            Bitmap bitmap = Bitmap.createBitmap(root.getWidth(), root.getHeight(),
                Bitmap.Config.ARGB_8888);
            root.draw(new Canvas(bitmap));
            File file = store.screenshot();
            try (FileOutputStream out = new FileOutputStream(file)) {
                bitmap.compress(Bitmap.CompressFormat.PNG, 100, out);
            }
            toast("Saved " + file.getAbsolutePath());
            copy(file.getAbsolutePath(), "Path copied");
        } catch (IOException | IllegalArgumentException error) {
            toast("Capture failed: " + error.getMessage());
        }
    }

    private void copy(String text, String said) {
        ClipboardManager clipboard = (ClipboardManager) getSystemService(Context.CLIPBOARD_SERVICE);
        if (clipboard == null) {
            return;
        }
        clipboard.setPrimaryClip(ClipData.newPlainText("victory", text));
        toast(said);
    }

    // ---- Status --------------------------------------------------------

    private View buildStatus() {
        LinearLayout screen = Ui.screen(this);
        screen.addView(progressCard());
        screen.addView(runningCard());
        if (!progress.blocked.isEmpty()) {
            screen.addView(blockedCard());
        }
        if (!progress.next.isEmpty()) {
            screen.addView(nextCard());
        }
        screen.addView(portCard());
        screen.addView(phoneCard());
        screen.addView(lastRunLiveCard());
        screen.addView(buildCard());
        return screen;
    }

    private View progressCard() {
        LinearLayout card = Ui.card(this, "How far the port has got");
        card.addView(Ui.figure(this, progress.percent + "%", "toward first frame"));
        card.addView(Ui.bar(this).percent(progress.percent));
        if (!progress.headline.isEmpty()) {
            card.addView(Ui.divider(this));
            card.addView(Ui.body(this, progress.headline, Ui.TEXT));
        }
        if (progress.error != null) {
            card.addView(Ui.body(this, progress.error, Ui.WARN));
        }
        return card;
    }

    private View runningCard() {
        LinearLayout card = Ui.card(this, "Running today");
        for (String item : progress.works) {
            card.addView(Ui.check(this, item));
        }
        return card;
    }

    private View blockedCard() {
        LinearLayout card = Ui.warningCard(this, "Blocked");
        for (String item : progress.blocked) {
            card.addView(Ui.blocked(this, item));
        }
        return card;
    }

    private View nextCard() {
        LinearLayout card = Ui.card(this, "Next");
        for (String item : progress.next) {
            card.addView(Ui.next(this, item));
        }
        return card;
    }

    /** Whether the port's own pieces are up, read now rather than written down. */
    private View portCard() {
        LinearLayout card = Ui.card(this, "The port, right now");
        Ui.Row library = Ui.row(this, Ui.DIM, "Host library", "checking", Ui.DIM);
        Ui.Row presenting = Ui.row(this, Ui.DIM, "Title presenting", "checking", Ui.DIM);
        Ui.Row tunnel = settings.usesTunnel()
            ? Ui.row(this, Ui.DIM, "Tunnel " + settings.tunnelPort(), "checking", Ui.DIM)
            : Ui.row(this, Ui.FAINT, "Tunnel", "not used", Ui.DIM);
        card.addView(library);
        card.addView(presenting);
        card.addView(tunnel.end());
        card.addView(Ui.caption(this,
            "Read from the host library and the loopback port, not from the record: this is "
                + "what the app can see right now."));
        if (settings.usesTunnel()) {
            probeTunnel(tunnel);
        }
        onLive(() -> {
            boolean loaded = Native.available();
            library.dot(loaded ? Ui.ACCENT : Ui.WARN)
                .value(loaded ? "loaded" : "not loaded", loaded ? Ui.ACCENT : Ui.WARN);
            Figures.PortState state = Figures.portState(
                sample.framesAvailable ? sample.presents : 0,
                sample.framesAvailable ? sample.presentAgeMillis : -1);
            presenting.dot(stateColour(state)).value(presentingLine(state),
                state == Figures.PortState.IDLE ? Ui.DIM : stateColour(state));
        });
        return card;
    }

    private String presentingLine(Figures.PortState state) {
        if (state == Figures.PortState.IDLE) {
            return "nothing yet";
        }
        if (state == Figures.PortState.STALLED) {
            return "stopped at " + sample.presents + " frames";
        }
        if (sample.fps < 0) {
            return sample.presents + " frames, measuring";
        }
        return Util.oneDecimal(sample.fps) + " a second";
    }

    private View phoneCard() {
        LinearLayout card = Ui.card(this, "This phone, now");
        Ui.Row ram = Ui.row(this, Ui.FAINT, "Memory", "--", Ui.TEXT);
        Ui.Row cpu = Ui.row(this, Ui.FAINT, "CPU", "--", Ui.TEXT);
        Ui.Row threads = Ui.row(this, Ui.FAINT, "Threads", "--", Ui.TEXT);
        Ui.Row gpu = Ui.row(this, Ui.FAINT, "GPU", "--", Ui.TEXT);
        Ui.Row frames = Ui.row(this, Ui.FAINT, "Frames", "--", Ui.TEXT);
        Ui.Row extent = Ui.row(this, Ui.FAINT, "Frame size", "--", Ui.TEXT);
        Ui.Row gap = Ui.row(this, Ui.FAINT, "Worst gap", "--", Ui.TEXT);
        card.addView(ram);
        card.addView(cpu);
        card.addView(threads);
        card.addView(gpu);
        card.addView(frames);
        card.addView(extent);
        card.addView(gap.end());
        TextView stall = Ui.body(this, "", Ui.WARN);
        card.addView(stall);
        card.addView(Ui.caption(this,
            "Memory and CPU come from /proc. The GPU number is the driver's own busy counter, "
                + "named per reading; where a kernel publishes none it says unavailable. "
                + "Frames are the title's own presents. When it stops, the host keeps the "
                + "surface alive by re-presenting its last frame, so a steady picture is not "
                + "evidence the title is drawing."));
        String model = Util.text("/sys/class/kgsl/kgsl-3d0/gpu_model");
        if (model != null) {
            card.addView(Ui.line(this, "GPU model", Util.trim(model, 40), Ui.TEXT));
        }
        onLive(() -> {
            ram.value(sample.ramLine(), Ui.TEXT);
            cpu.value(sample.cpuLine(), Ui.TEXT);
            threads.value(threadsLine(), Ui.TEXT);
            gpu.value(sample.gpuPercent == null ? "unavailable"
                : sample.gpuLine() + " from " + sample.gpuSource, Ui.TEXT);
            frames.value(sample.fpsLine(), Ui.TEXT);
            extent.value(titleExtent(), Ui.TEXT);
            gap.value(sample.jitterLine(), Ui.TEXT);
            if (sample.stalled) {
                stall.setText("The title presented " + sample.presents
                    + (sample.presents == 1 ? " frame" : " frames")
                    + " and has not presented another for "
                    + Util.oneDecimal(sample.presentAgeMillis / 1000.0)
                    + " s. The host keeps the surface alive; the picture is the last frame.");
            } else {
                stall.setText("");
            }
        });
        return card;
    }

    private String threadsLine() {
        StringBuilder busy = new StringBuilder();
        for (Meters.ThreadCpu thread : sample.threads) {
            if (busy.length() > 0) {
                busy.append(System.lineSeparator());
            }
            busy.append(thread.name).append(' ').append(Util.oneDecimal(thread.percent)).append('%');
            if (busy.length() > 48) {
                break;
            }
        }
        return busy.length() == 0 ? "unavailable" : busy.toString();
    }

    /**
     * When this process started, as an epoch time.
     *
     * <p>{@code Process.getStartElapsedRealtime()} is on the same monotonic clock as
     * {@code SystemClock.elapsedRealtime()}, so the difference is how long this process
     * has been up, and the wall clock minus that is when it began. The record's own
     * timestamps are wall clock, so this is the form they can be compared in.
     */
    private static long processStartedMillis() {
        long uptime = android.os.SystemClock.elapsedRealtime()
            - android.os.Process.getStartElapsedRealtime();
        return System.currentTimeMillis() - uptime;
    }

    /** The last run, re-read every second so a live run's frame count climbs. */
    private View lastRunLiveCard() {        LinearLayout card = Ui.card(this, "The last run");
        Ui.Row started = Ui.row(this, Ui.FAINT, "Started", "--", Ui.TEXT);
        Ui.Row frames = Ui.row(this, Ui.FAINT, "Frames presented", "--", Ui.TEXT);
        Ui.Row state = Ui.row(this, Ui.FAINT, "State", "--", Ui.TEXT);
        card.addView(started);
        card.addView(frames);
        card.addView(state.end());
        TextView detail = Ui.body(this, "", Ui.DIM);
        card.addView(detail);
        onLive(() -> {
            LastRun.Record record = lastRun.read();
            String persisted = store.properties().getProperty("run.state");
            if (!record.present) {
                started.value("no run recorded", Ui.DIM);
                frames.value("--", Ui.DIM);
                state.dot(Ui.FAINT).value("--", Ui.DIM);
                detail.setText("");
                detail.setVisibility(View.GONE);
                return;
            }
            started.value(Util.stamp(record.started), Ui.TEXT);
            frames.value(record.frames > 0 ? Long.toString(record.frames) : "none",
                record.frames > 0 ? Ui.TEXT : Ui.DIM);
            Figures.RunState runState = Figures.runState(persisted, record.started,
                processStartedMillis());
            switch (runState) {
                case RUNNING -> state.dot(Ui.ACCENT).value("running", Ui.ACCENT);
                case ENDED -> state.dot(Ui.ACCENT).value("ended", Ui.ACCENT);
                case INTERRUPTED -> state.dot(Ui.WARN).value("no ending", Ui.WARN);
                default -> state.dot(Ui.FAINT).value("--", Ui.DIM);
            }
            String note = record.stall != null ? record.stall : record.answer;
            if (note == null && runState == Figures.RunState.INTERRUPTED) {
                // The record still says running and nothing here has presented since this
                // process started, so nothing finished the run: say what that means.
                note = "No ending was written: the process was killed or the phone "
                    + "restarted before this launcher came back.";
            }
            detail.setText(note == null ? "" : note);
            detail.setTextColor(runState == Figures.RunState.INTERRUPTED ? Ui.WARN : Ui.DIM);
            detail.setVisibility(note == null ? View.GONE : View.VISIBLE);
        });
        return card;
    }
}
