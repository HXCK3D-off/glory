package com.victory.android;

import android.content.Context;
import android.graphics.Canvas;
import android.graphics.Color;
import android.graphics.Paint;
import android.graphics.RectF;
import android.graphics.Typeface;
import android.util.TypedValue;
import android.view.View;

import java.util.List;

/**
 * The floating HUD: a handful of monospace lines on a translucent panel.
 *
 * <p>It draws itself and nothing else - no children, no animation - so a HUD update
 * is one {@link #setContent} and one invalidate, twice a second. The stall warning
 * is drawn in the warning colour under the measurements, and it only exists when
 * the title has stopped presenting, which is the one thing about a live run that is
 * worth interrupting the panel for.
 *
 * <p>One thing replaces the lines instead of adding to them: while the port is compiling
 * its pipelines, the panel is a single strip - the caption and the count on one row, a
 * thin bar under it - because for those minutes there is nothing else true to say, and
 * the person is watching the count to know whether the load is moving.
 */
final class HudView extends View {

    private static final String COMPILING = "Compiling pipelines";

    private final Paint text = new Paint(Paint.ANTI_ALIAS_FLAG);
    private final Paint label = new Paint(Paint.ANTI_ALIAS_FLAG);
    private final Paint panel = new Paint(Paint.ANTI_ALIAS_FLAG);
    private final Paint track = new Paint(Paint.ANTI_ALIAS_FLAG);
    private final Paint fill = new Paint(Paint.ANTI_ALIAS_FLAG);
    private final RectF bounds = new RectF();
    private List<String> lines = List.of();
    private String stall;
    private CompileProgress compile;

    HudView(Context context) {
        super(context);
        text.setTypeface(Typeface.MONOSPACE);
        text.setTextSize(TypedValue.applyDimension(TypedValue.COMPLEX_UNIT_SP, 13,
            context.getResources().getDisplayMetrics()));
        text.setColor(Ui.TEXT);
        label.setTextSize(TypedValue.applyDimension(TypedValue.COMPLEX_UNIT_SP, 13,
            context.getResources().getDisplayMetrics()));
        label.setColor(Ui.TEXT);
        panel.setColor(Color.argb(170, 0, 0, 0));
        track.setColor(0xFF2A2F31);
        fill.setColor(Ui.ACCENT);
    }

    void setTextSizeSp(float size) {
        float scaled = TypedValue.applyDimension(TypedValue.COMPLEX_UNIT_SP, size,
            getResources().getDisplayMetrics());
        text.setTextSize(scaled);
        label.setTextSize(scaled);
        requestLayout();
        invalidate();
    }

    void setContent(List<String> lines, String stall) {
        this.lines = lines;
        this.stall = stall;
        this.compile = null;
        requestLayout();
        invalidate();
    }

    /** One strip for as long as the port is compiling; null is the ordinary HUD. */
    void showCompiling(CompileProgress progress) {
        this.compile = progress;
        this.lines = List.of();
        this.stall = null;
        requestLayout();
        invalidate();
    }

    private float lineHeight() {
        Paint.FontMetrics metrics = text.getFontMetrics();
        return metrics.descent - metrics.ascent;
    }

    private int rows() {
        return lines.size() + (stall == null ? 0 : 1);
    }

    private float barHeight() {
        return Ui.dp(getContext(), 3);
    }

    @Override
    protected void onMeasure(int widthMeasureSpec, int heightMeasureSpec) {
        float pad = Ui.dp(getContext(), 10);
        if (compile != null) {
            float countWidth = compile.count().isEmpty() ? 0 : text.measureText(compile.count());
            float width = Math.max(label.measureText(COMPILING) + Ui.dp(getContext(), 24) + countWidth,
                Ui.dp(getContext(), 190));
            int height = (int) Math.ceil(lineHeight() + Ui.dp(getContext(), 8) + barHeight() + pad * 2);
            setMeasuredDimension((int) Math.ceil(width + pad * 2), height);
            return;
        }
        float widest = 0;
        for (String line : lines) {
            widest = Math.max(widest, text.measureText(line));
        }
        if (stall != null) {
            widest = Math.max(widest, text.measureText(stall));
        }
        int width = (int) Math.ceil(widest + pad * 2);
        int height = (int) Math.ceil(lineHeight() * Math.max(1, rows()) + pad * 2);
        setMeasuredDimension(width, height);
    }

    @Override
    protected void onDraw(Canvas canvas) {
        float pad = Ui.dp(getContext(), 10);
        bounds.set(0, 0, getWidth(), getHeight());
        canvas.drawRoundRect(bounds, Ui.dp(getContext(), 8), Ui.dp(getContext(), 8), panel);
        if (compile != null) {
            drawCompiling(canvas, pad);
            return;
        }
        Paint.FontMetrics metrics = text.getFontMetrics();
        float baseline = pad - metrics.ascent;
        for (String line : lines) {
            canvas.drawText(line, pad, baseline, text);
            baseline += lineHeight();
        }
        if (stall != null) {
            text.setColor(Ui.WARN);
            canvas.drawText(stall, pad, baseline, text);
            text.setColor(Ui.TEXT);
        }
    }

    /**
     * The strip: the caption and the count on one row, the bar under both.
     *
     * <p>The bar is indeterminate when the port gave no total, and it then moves on the
     * tick that is already running rather than on an animation: a HUD that animates is a
     * HUD that draws sixty times a second on top of the title.
     */
    private void drawCompiling(Canvas canvas, float pad) {
        Paint.FontMetrics metrics = text.getFontMetrics();
        float baseline = pad - metrics.ascent;
        String count = compile.count();
        canvas.drawText(COMPILING, pad, baseline, label);
        if (!count.isEmpty()) {
            canvas.drawText(count, getWidth() - pad - text.measureText(count), baseline, text);
        }
        float top = pad + (metrics.descent - metrics.ascent) + Ui.dp(getContext(), 8);
        float left = pad;
        float right = getWidth() - pad;
        float radius = barHeight() / 2;
        bounds.set(left, top, right, top + barHeight());
        canvas.drawRoundRect(bounds, radius, radius, track);
        if (compile.knownTotal() && compile.fraction() >= 0) {
            int width = Figures.barWidth((int) (right - left), Math.round(compile.fraction() * 100));
            if (width > 0) {
                bounds.set(left, top, left + width, top + barHeight());
                canvas.drawRoundRect(bounds, radius, radius, fill);
            }
            return;
        }
        float segment = (right - left) * 0.28f;
        float phase = (System.currentTimeMillis() % 1800L) / 1800f;
        phase = phase < 0.5f ? phase * 2f : (1f - phase) * 2f;
        float x = left + ((right - left) - segment) * phase;
        bounds.set(x, top, x + segment, top + barHeight());
        canvas.drawRoundRect(bounds, radius, radius, fill);
    }
}
