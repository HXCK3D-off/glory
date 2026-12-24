package com.victory.android;

import android.content.Context;
import android.graphics.Canvas;
import android.graphics.Color;
import android.graphics.Paint;
import android.graphics.RectF;
import android.graphics.Typeface;
import android.util.TypedValue;
import android.view.MotionEvent;
import android.view.View;

import java.util.ArrayList;
import java.util.List;
import java.util.Locale;

/**
 * The test harness panel: the stats line, the on-screen buttons, the scrolling log pane and the
 * gamepad overlay, drawn over the bottom of the title's own live surface.
 *
 * <p>The frame is the activity's surface and this view never touches it: the panel is an overlay
 * window anchored to the bottom of the screen, so the top of the screen is the title's presented
 * frame and everything under it is what the host is doing. The compile strip is the same
 * {@link CompileProgress} the launcher's HUD reads, from the same file, so the two never disagree.
 */
final class HarnessView extends View {

    interface Listener {
        void onButton(String name);
    }

    private static final String[] BUTTONS = {"Up", "Down", "Left", "Right", "Enter", "Esc", "Pad"};
    private static final String[] PAD_BUTTONS = {"X", "Y", "A", "B"};

    private final Paint text = new Paint(Paint.ANTI_ALIAS_FLAG);
    private final Paint label = new Paint(Paint.ANTI_ALIAS_FLAG);
    private final Paint panel = new Paint(Paint.ANTI_ALIAS_FLAG);
    private final Paint track = new Paint(Paint.ANTI_ALIAS_FLAG);
    private final Paint fill = new Paint(Paint.ANTI_ALIAS_FLAG);
    private final Paint button = new Paint(Paint.ANTI_ALIAS_FLAG);
    private final Paint buttonDown = new Paint(Paint.ANTI_ALIAS_FLAG);
    private final Paint buttonText = new Paint(Paint.ANTI_ALIAS_FLAG);
    private final RectF bounds = new RectF();

    private String stats = "";
    private List<String> log = new ArrayList<>();
    private CompileProgress compile;
    private boolean pad;
    private Listener listener;
    private int pressed = -1;

    HarnessView(Context context) {
        super(context);
        float size = TypedValue.applyDimension(TypedValue.COMPLEX_UNIT_SP, 12,
            context.getResources().getDisplayMetrics());
        text.setTypeface(Typeface.MONOSPACE);
        text.setTextSize(size);
        text.setColor(Ui.TEXT);
        label.setTypeface(Typeface.MONOSPACE);
        label.setTextSize(size);
        label.setColor(Ui.DIM);
        buttonText.setTypeface(Typeface.MONOSPACE);
        buttonText.setTextSize(size);
        buttonText.setColor(Ui.TEXT);
        buttonText.setTextAlign(Paint.Align.CENTER);
        panel.setColor(Color.argb(220, 0, 0, 0));
        track.setColor(0xFF2A2F31);
        fill.setColor(Ui.ACCENT);
        button.setColor(0xFF1B2022);
        buttonDown.setColor(Ui.ACCENT_DEEP);
    }

    void setListener(Listener listener) {
        this.listener = listener;
    }

    void setStats(String stats) {
        this.stats = stats == null ? "" : stats;
        invalidate();
    }

    void setLog(List<String> lines) {
        this.log = lines == null ? new ArrayList<>() : lines;
        invalidate();
    }

    void setCompile(CompileProgress progress) {
        this.compile = progress;
        invalidate();
    }

    void setPad(boolean pad) {
        this.pad = pad;
        invalidate();
    }

    private float lineHeight() {
        Paint.FontMetrics metrics = text.getFontMetrics();
        return metrics.descent - metrics.ascent;
    }

    private float buttonHeight() {
        return Ui.dp(getContext(), 34);
    }

    private float buttonGap() {
        return Ui.dp(getContext(), 6);
    }

    private float padHeight() {
        return Ui.dp(getContext(), 110);
    }

    private float logTop() {
        return Ui.dp(getContext(), 8) + lineHeight() + Ui.dp(getContext(), 8)
            + buttonHeight() + Ui.dp(getContext(), 8);
    }

    private float logHeight() {
        float bottom = pad ? padHeight() + Ui.dp(getContext(), 8) : 0f;
        return Math.max(lineHeight() * 3, getHeight() - logTop() - bottom - Ui.dp(getContext(), 8));
    }

    @Override
    protected void onMeasure(int widthMeasureSpec, int heightMeasureSpec) {
        int width = MeasureSpec.getSize(widthMeasureSpec);
        float height = logTop() + lineHeight() * 8
            + (pad ? padHeight() + Ui.dp(getContext(), 8) : 0)
            + Ui.dp(getContext(), 8);
        setMeasuredDimension(width, (int) Math.ceil(height));
    }

    @Override
    protected void onDraw(Canvas canvas) {
        float padPx = Ui.dp(getContext(), 10);
        bounds.set(0, 0, getWidth(), getHeight());
        canvas.drawRect(bounds, panel);

        Paint.FontMetrics metrics = text.getFontMetrics();
        float baseline = padPx - metrics.ascent;

        if (compile != null && compile.compiling()) {
            drawCompiling(canvas, padPx, baseline);
            return;
        }

        canvas.drawText(stats, padPx, baseline, text);

        float top = padPx + lineHeight() + Ui.dp(getContext(), 8);
        float gap = buttonGap();
        float width = (getWidth() - padPx * 2 - gap * (BUTTONS.length - 1)) / BUTTONS.length;
        for (int i = 0; i < BUTTONS.length; i++) {
            float left = padPx + i * (width + gap);
            bounds.set(left, top, left + width, top + buttonHeight());
            canvas.drawRoundRect(bounds, Ui.dp(getContext(), 6), Ui.dp(getContext(), 6),
                i == pressed ? buttonDown : button);
            float textY = top + buttonHeight() / 2 - (metrics.ascent + metrics.descent) / 2;
            canvas.drawText(BUTTONS[i], left + width / 2, textY, buttonText);
        }

        float logY = logTop();
        float logH = logHeight();
        int rows = Math.max(1, (int) (logH / lineHeight()));
        int start = Math.max(0, log.size() - rows);
        float y = logY - metrics.ascent;
        for (int i = start; i < log.size(); i++) {
            canvas.drawText(log.get(i), padPx, y, text);
            y += lineHeight();
        }

        if (pad) {
            drawPad(canvas, padPx, getHeight() - padHeight() - Ui.dp(getContext(), 8));
        }
    }

    private void drawCompiling(Canvas canvas, float padPx, float baseline) {
        String count = compile.count();
        canvas.drawText("Compiling pipelines", padPx, baseline, label);
        if (!count.isEmpty()) {
            canvas.drawText(count, getWidth() - padPx - text.measureText(count), baseline, text);
        }
        float top = padPx + lineHeight() + Ui.dp(getContext(), 8);
        float left = padPx;
        float right = getWidth() - padPx;
        float height = Ui.dp(getContext(), 3);
        float radius = height / 2;
        bounds.set(left, top, right, top + height);
        canvas.drawRoundRect(bounds, radius, radius, track);
        if (compile.knownTotal() && compile.fraction() >= 0) {
            int width = Figures.barWidth((int) (right - left), Math.round(compile.fraction() * 100));
            if (width > 0) {
                bounds.set(left, top, left + width, top + height);
                canvas.drawRoundRect(bounds, radius, radius, fill);
            }
            return;
        }
        float segment = (right - left) * 0.28f;
        float phase = (System.currentTimeMillis() % 1800L) / 1800f;
        phase = phase < 0.5f ? phase * 2f : (1f - phase) * 2f;
        float x = left + ((right - left) - segment) * phase;
        bounds.set(x, top, x + segment, top + height);
        canvas.drawRoundRect(bounds, radius, radius, fill);
    }

    private void drawPad(Canvas canvas, float padPx, float top) {
        Paint.FontMetrics metrics = text.getFontMetrics();
        float size = Ui.dp(getContext(), 46);
        float gap = Ui.dp(getContext(), 10);
        float left = padPx;
        for (int i = 0; i < PAD_BUTTONS.length; i++) {
            float x = left + i * (size + gap);
            bounds.set(x, top, x + size, top + size);
            canvas.drawRoundRect(bounds, Ui.dp(getContext(), 8), Ui.dp(getContext(), 8), button);
            float textY = top + size / 2 - (metrics.ascent + metrics.descent) / 2;
            canvas.drawText(PAD_BUTTONS[i], x + size / 2, textY, buttonText);
        }
        float stick = Ui.dp(getContext(), 70);
        float stickLeft = getWidth() - padPx - stick;
        bounds.set(stickLeft, top, stickLeft + stick, top + stick);
        canvas.drawRoundRect(bounds, stick / 2, stick / 2, button);
        bounds.set(stickLeft + stick / 2 - Ui.dp(getContext(), 14), top + stick / 2 - Ui.dp(getContext(), 14),
            stickLeft + stick / 2 + Ui.dp(getContext(), 14), top + stick / 2 + Ui.dp(getContext(), 14));
        canvas.drawRoundRect(bounds, Ui.dp(getContext(), 14), Ui.dp(getContext(), 14), buttonDown);
    }

    @Override
    public boolean onTouchEvent(MotionEvent event) {
        float padPx = Ui.dp(getContext(), 10);
        float gap = buttonGap();
        float width = (getWidth() - padPx * 2 - gap * (BUTTONS.length - 1)) / BUTTONS.length;
        float top = padPx + lineHeight() + Ui.dp(getContext(), 8);
        int action = event.getActionMasked();
        if (action == MotionEvent.ACTION_DOWN || action == MotionEvent.ACTION_MOVE) {
            int hit = -1;
            float x = event.getX();
            float y = event.getY();
            if (y >= top && y <= top + buttonHeight()) {
                for (int i = 0; i < BUTTONS.length; i++) {
                    float left = padPx + i * (width + gap);
                    if (x >= left && x <= left + width) {
                        hit = i;
                        break;
                    }
                }
            }
            if (hit != pressed) {
                pressed = hit;
                invalidate();
            }
            if (action == MotionEvent.ACTION_DOWN && hit >= 0) {
                String name = BUTTONS[hit];
                if ("Pad".equals(name)) {
                    pad = !pad;
                    invalidate();
                }
                if (listener != null) {
                    listener.onButton(name);
                }
            }
            return true;
        }
        if (action == MotionEvent.ACTION_UP || action == MotionEvent.ACTION_CANCEL) {
            pressed = -1;
            invalidate();
            return true;
        }
        return super.onTouchEvent(event);
    }

    /** The stats line the harness shows: fps, app memory, free memory, wired memory, warnings, build, offline. */
    static String statsLine(Meters.Sample sample, int warnings) {
        String fps = sample.fps < 0 || sample.stalled
            ? "fps --"
            : String.format(Locale.US, "fps %.1f", sample.fps);
        String app = String.format(Locale.US, "app %.1f GB", sample.processRss / 1073741824.0);
        String free = sample.ramTotal <= 0
            ? "free --"
            : String.format(Locale.US, "free %.1f GB", sample.ramAvailable / 1073741824.0);
        String wired = String.format(Locale.US, "wired %.1f GB", wiredBytes() / 1073741824.0);
        return fps + "  " + app + "  " + free + "  " + wired
            + "  warn " + warnings + "  " + BuildConfig.BUILD_STAMP + "  Offline";
    }

    private static long wiredBytes() {
        String meminfo = Util.text("/proc/meminfo");
        if (meminfo == null) {
            return 0;
        }
        for (String line : meminfo.split("\n")) {
            if (line.startsWith("Mlocked:") || line.startsWith("Unevictable:")) {
                String[] fields = line.trim().split("\\s+");
                if (fields.length >= 2) {
                    try {
                        return Long.parseLong(fields[1]) * 1024L;
                    } catch (NumberFormatException ignored) {
                        return 0;
                    }
                }
            }
        }
        return 0;
    }
}
