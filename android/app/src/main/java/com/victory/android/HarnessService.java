package com.victory.android;

import android.app.Service;
import android.content.Context;
import android.content.Intent;
import android.graphics.PixelFormat;
import android.os.Handler;
import android.os.IBinder;
import android.os.Looper;
import android.util.Log;
import android.view.Gravity;
import android.view.WindowManager;

import java.util.ArrayList;
import java.util.List;

/**
 * The test harness overlay: a bottom panel over the title's own live surface, showing the stats
 * line, the on-screen buttons, the scrolling log pane and the gamepad overlay.
 *
 * <p>It is a service for the same reason the HUD is: the game activity owns the screen, and an
 * overlay window is the one way to draw on top of it without touching the title. It samples at
 * two hertz and never per frame, and it reads the same {@code files/victory/compile-progress} the
 * launcher's HUD reads.
 */
public final class HarnessService extends Service {

    static final String ACTION_START = "com.victory.android.action.HARNESS_START";
    static final String ACTION_STOP = "com.victory.android.action.HARNESS_STOP";

    private static final long PERIOD_MS = 500;
    private static final String TAG = "victory-harness";

    private final Handler handler = new Handler(Looper.getMainLooper());
    private WindowManager windows;
    private HarnessView view;
    private Meters meters;
    private Store store;
    private WindowManager.LayoutParams params;
    private boolean visible;
    private int warnings;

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
        meters = new Meters();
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
        if (!Diagnostics.overlayPermission(this)) {
            Log.w(TAG, "no SYSTEM_ALERT_WINDOW: the harness cannot draw");
            return;
        }
        windows = (WindowManager) getSystemService(Context.WINDOW_SERVICE);
        if (windows == null) {
            return;
        }
        view = new HarnessView(this);
        view.setListener(name -> Log.i(TAG, "button " + name));
        params = new WindowManager.LayoutParams(
            WindowManager.LayoutParams.MATCH_PARENT,
            WindowManager.LayoutParams.WRAP_CONTENT,
            WindowManager.LayoutParams.TYPE_APPLICATION_OVERLAY,
            WindowManager.LayoutParams.FLAG_NOT_FOCUSABLE
                | WindowManager.LayoutParams.FLAG_LAYOUT_IN_SCREEN,
            PixelFormat.TRANSLUCENT);
        params.gravity = Gravity.BOTTOM | Gravity.START;
        params.layoutInDisplayCutoutMode =
            WindowManager.LayoutParams.LAYOUT_IN_DISPLAY_CUTOUT_MODE_SHORT_EDGES;
        try {
            windows.addView(view, params);
        } catch (RuntimeException error) {
            Log.w(TAG, "the harness window was refused: " + error.getMessage());
            view = null;
            return;
        }
        visible = true;
        handler.postDelayed(tick, PERIOD_MS);
        Log.i(TAG, "watching the run");
    }

    private void sample() {
        if (view == null) {
            return;
        }
        Meters.Sample sample = meters.sample();
        CompileProgress compiling = CompileProgress.read(store.compileProgress(),
            System.currentTimeMillis(), CompileProgress.STALE_MS);
        view.setCompile(compiling);
        view.setStats(HarnessView.statsLine(sample, warnings));
        view.setLog(logLines());
    }

    private List<String> logLines() {
        List<String> lines = new ArrayList<>();
        String logcat = Util.shell("logcat", "-d", "-v", "time", "-s", "victory:V", "-t", "200");
        if (logcat == null) {
            return lines;
        }
        for (String line : logcat.split("\n")) {
            if (line.contains(" I victory") || line.contains(" W victory")) {
                lines.add(line.length() > 160 ? line.substring(0, 160) : line);
            }
        }
        return lines;
    }

    private void stop() {
        visible = false;
        handler.removeCallbacksAndMessages(null);
        if (view != null && windows != null) {
            try {
                windows.removeView(view);
            } catch (RuntimeException ignored) {
                // Already gone: the window manager took it with the process.
            }
        }
        view = null;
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

    static Intent startIntent(Context context) {
        return new Intent(context, HarnessService.class).setAction(ACTION_START);
    }

    static Intent stopIntent(Context context) {
        return new Intent(context, HarnessService.class).setAction(ACTION_STOP);
    }
}
