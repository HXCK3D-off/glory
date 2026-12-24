package com.victory.android;

import android.app.NativeActivity;
import android.content.Intent;
import android.os.Bundle;

/**
 * The title's activity.
 *
 * <p>It is a Java subclass of {@link NativeActivity} for one reason: the framework
 * activity cannot tell anyone that it finished, and the last-run panel needs an
 * ending it can trust. The native side is unchanged - the {@code lib_name} meta-data
 * in the manifest still loads {@code libvictory_android.so} and calls
 * {@code android_main}, and nothing here touches a frame.
 *
 * <p>A run that crashes never reaches {@link #onDestroy}, which is exactly why the
 * launcher also treats a stale {@code run.state=running} as "no ending was written".
 * The absence is the record.
 *
 * <p>The harness panel is started here rather than only from the launcher's Play
 * button, because a test run starts this activity directly: the runner's
 * {@code am start -n .../GameActivity} never goes through Play, and a harness that
 * only Play starts is a harness no test run shows.
 */
public final class GameActivity extends NativeActivity {

    @Override
    protected void onCreate(Bundle savedInstanceState) {
        super.onCreate(savedInstanceState);
        if (Diagnostics.overlayPermission(this)) {
            startService(HarnessService.startIntent(this));
        }
    }

    @Override
    protected void onDestroy() {
        new LastRun(new Store(this)).ended("The game activity finished at "
            + Util.stamp(System.currentTimeMillis()) + ".");
        stopService(HarnessService.stopIntent(this));
        super.onDestroy();
    }
}
