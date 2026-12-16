package com.victory.android;

import android.app.Service;
import android.content.Context;
import android.content.Intent;
import android.graphics.PixelFormat;
import android.os.Handler;
import android.os.IBinder;
import android.os.Looper;
import android.util.Log;
import android.view.WindowManager;

import java.util.Properties;

/**
 * The floating HUD, and the launcher's only view of a run that is happening.
 *
 * <p>It exists as a service because the game activity owns the screen: an overlay
 * window owned by a service outlives any activity of this app and is the one way to
 * draw on top of the title without touching it.
 *
 * <p>Two rules shape it. It samples at two hertz and never per frame - the frame
 * path is the title's and the host's, and this must not compete with it. And it
 * draws only when the person asked for the HUD: the service still runs without it,
 * because the run record it writes (frames, the moment presenting stopped) is the
 * thing the last-crash panel is built from.
 *
 * <p>Without {@code SYSTEM_ALERT_WINDOW} there is no window to add. The service then
 * stops and says so in logcat; the launcher is where the person sees why.
 */
public final class OverlayService extends Service {

    static final String ACTION_START = "com.victory.android.action.OVERLAY_START";
    static final String ACTION_STOP = "com.victory.android.action.OVERLAY_STOP";

    /** Two hertz: fast enough to see a stall, slow enough to cost nothing. */
    private static final long PERIOD_MS = 500;
    /** How often the run record is written while the title runs. */
    private static final int RECORD_EVERY = 20;

    private static final String TAG = "victory-overlay";

    private final Handler handler = new Handler(Looper.getMainLooper());
    private WindowManager windows;
    private HudView hud;
    private Meters meters;
    private HudLayout layout;
    private LastRun run;
    private Store store;
    private WindowManager.LayoutParams params;
    private long lastPresentAge = -1;
    private boolean stalled;
    private boolean visible;
    private int ticks;

    private final Runnable tick = new Runnable() {
        @Override
        public void run() {
            if (!visible) {
                return;
            }
            sample();
            handler.postDelayed(this, PERIOD_MS);
        }
    };

    @Override
    public void onCreate() {
        super.onCreate();
        store = new Store(this);
        run = new LastRun(store);
        meters = new Meters();
        Properties properties = store.properties();
        layout = HudLayout.load(properties);
    }

    @Override
    public int onStartCommand(Intent intent, int flags, int startId) {
        String action = intent == null ? ACTION_START : intent.getAction();
        if (ACTION_STOP.equals(action)) {
            stop();
            stopSelf();
            return START_NOT_STICKY;
        }
        if (!visible) {
            start();
        }
        return START_STICKY;
    }

    private void start() {
        Properties properties = store.properties();
        boolean hudWanted = Boolean.parseBoolean(properties.getProperty("hud.enabled", "true"));
        if (!Diagnostics.overlayPermission(this)) {
            Log.w(TAG, "no SYSTEM_ALERT_WINDOW: the HUD cannot draw, the run is still recorded");
        } else if (hudWanted) {
            addWindow();
        }
        visible = true;
        handler.postDelayed(tick, PERIOD_MS);
        Log.i(TAG, "watching the run" + (hud == null ? " without a HUD" : ""));
    }

    private void addWindow() {
        windows = (WindowManager) getSystemService(Context.WINDOW_SERVICE);
        if (windows == null) {
            return;
        }
        hud = new HudView(this);
        hud.setTextSizeSp(layout.scale().size);
        params = new WindowManager.LayoutParams(
            WindowManager.LayoutParams.WRAP_CONTENT,
            WindowManager.LayoutParams.WRAP_CONTENT,
            WindowManager.LayoutParams.TYPE_APPLICATION_OVERLAY,
            WindowManager.LayoutParams.FLAG_NOT_FOCUSABLE
                | WindowManager.LayoutParams.FLAG_NOT_TOUCHABLE
                | WindowManager.LayoutParams.FLAG_LAYOUT_IN_SCREEN
                | WindowManager.LayoutParams.FLAG_LAYOUT_NO_LIMITS,
            PixelFormat.TRANSLUCENT);
        params.gravity = layout.corner().gravity();
        int margin = Ui.dp(this, 12);
        params.x = margin;
        params.y = margin;
        params.layoutInDisplayCutoutMode =
            WindowManager.LayoutParams.LAYOUT_IN_DISPLAY_CUTOUT_MODE_SHORT_EDGES;
        try {
            windows.addView(hud, params);
        } catch (RuntimeException error) {
            Log.w(TAG, "the HUD window was refused: " + error.getMessage());
            hud = null;
        }
    }

    private void sample() {
        Meters.Sample sample = meters.sample();
        lastPresentAge = presentAgeMillis(sample);
        String stallLine = HudLayout.stall(lastPresentAge, sample.presents);
        if (hud != null) {
            // The load is the one time the panel says something other than the run's
            // numbers: while the port compiles, nothing it could measure has happened yet.
            CompileProgress compiling = CompileProgress.read(store.compileProgress(),
                System.currentTimeMillis(), CompileProgress.STALE_MS);
            if (compiling.compiling()) {
                hud.showCompiling(compiling);
            } else {
                hud.setContent(layout.lines(sample),
                    stallLine == null ? null : "stall " + stallLine);
            }
        }
        // The first stall of a run is the one worth keeping: a title that stalls
        // repeatedly has already said the same thing.
        if (stallLine != null && !stalled) {
            stalled = true;
            run.note(sample.presents,
                "At " + Util.stamp(System.currentTimeMillis()) + " the title had presented "
                    + sample.presents + " frames, then " + stallLine + ".");
        } else if (++ticks % RECORD_EVERY == 0) {
            run.note(sample.presents, null);
        }
    }

    private static long presentAgeMillis(Meters.Sample sample) {
        if (!sample.framesAvailable) {
            return -1;
        }
        return Native.available() ? Native.lastPresentAgeMillis() : -1;
    }

    private void stop() {
        if (visible) {
            run.note(meters.sample().presents, null);
        }
        visible = false;
        handler.removeCallbacksAndMessages(null);
        if (hud != null && windows != null) {
            try {
                windows.removeView(hud);
            } catch (RuntimeException ignored) {
                // Already gone: the window manager took it with the process.
            }
        }
        hud = null;
        windows = null;
    }

    @Override
    public void onDestroy() {
        stop();
        super.onDestroy();
    }

    @Override
    public IBinder onBind(Intent intent) {
        return null;
    }

    /** The intent the launcher sends to start watching a run. */
    static Intent startIntent(Context context) {
        return new Intent(context, OverlayService.class).setAction(ACTION_START);
    }

    /** The intent the launcher sends when the run is over. */
    static Intent stopIntent(Context context) {
        return new Intent(context, OverlayService.class).setAction(ACTION_STOP);
    }
}
