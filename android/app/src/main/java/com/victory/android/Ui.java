package com.victory.android;

import android.content.Context;
import android.content.res.ColorStateList;
import android.graphics.Canvas;
import android.graphics.ColorFilter;
import android.graphics.Paint;
import android.graphics.Path;
import android.graphics.PixelFormat;
import android.graphics.Rect;
import android.graphics.RectF;
import android.graphics.Typeface;
import android.graphics.drawable.Drawable;
import android.graphics.drawable.GradientDrawable;
import android.graphics.drawable.LayerDrawable;
import android.view.Gravity;
import android.view.View;
import android.view.ViewGroup;
import android.widget.CompoundButton;
import android.widget.LinearLayout;
import android.widget.Switch;
import android.widget.TextView;

import java.util.Locale;
import java.util.function.IntConsumer;

/**
 * The launcher's whole look, in one file.
 *
 * <p>Platform views only: this APK has no Kotlin, no Compose and no AndroidX, and
 * every view here is built in code so the build has nothing to resolve beyond the
 * SDK it already needs. The design is the dark one from the mockups: a near-black
 * ground with a faint grid, cards one tone above it, one green for "this is fine"
 * and "this is the action", amber for "this needs you", red for "this is wrong".
 * Anything that is a measurement is monospace; anything that is a label is not.
 *
 * <p>Every helper here exists because a screen needed it twice. A card, its section
 * label, a status row, a pill, a bar, a segmented control and a toggle are the whole
 * vocabulary the five tabs are written in.
 */
final class Ui {

    // ---- palette -------------------------------------------------------

    /** The ground: near-black, with the mockups' faint grid drawn over it. */
    static final int BACKGROUND = 0xFF08090A;
    /** A card's fill: one tone above the ground, never two. */
    static final int CARD = 0xFF121516;
    /** The raised tone: chips, the header pill, the selected segment. */
    static final int CARD_HIGH = 0xFF191D1F;
    static final int STROKE = 0xFF232829;
    /** The hairline between two rows of the same card. */
    static final int HAIRLINE = 0xFF1E2325;
    static final int TEXT = 0xFFEDEFEF;
    static final int DIM = 0xFF8B9399;
    static final int FAINT = 0xFF5C6469;
    static final int ACCENT = 0xFF4CC85E;
    /** The darker green under the play button's gradient. */
    static final int ACCENT_DEEP = 0xFF2C8F3F;
    /** Text on a solid green fill. */
    static final int ON_ACCENT = 0xFF06170A;
    static final int WARN = 0xFFE3A63C;
    static final int BAD = 0xFFE07070;
    /** The amber card: a fill dark enough for amber text, with a warn-coloured edge. */
    private static final int WARN_FILL = 0xFF1C1710;
    private static final int WARN_STROKE = 0xFF4B3B1D;

    private Ui() {
    }

    static int dp(Context context, float value) {
        return Math.round(value * context.getResources().getDisplayMetrics().density);
    }

    /** The same colour at another alpha, for tints and faint strokes. */
    static int alpha(int colour, int alpha) {
        return (colour & 0x00FFFFFF) | (alpha << 24);
    }

    // ---- ground and cards ----------------------------------------------

    /** The background every screen sits on, with room for the system bars. */
    static LinearLayout screen(Context context) {
        LinearLayout column = new LinearLayout(context);
        column.setOrientation(LinearLayout.VERTICAL);
        int pad = dp(context, 18);
        column.setPadding(pad, dp(context, 6), pad, dp(context, 24));
        return column;
    }

    /**
     * The near-black ground with the mockups' grid over it. Drawn rather than
     * shipped as an image: it is fourteen lines of paint and no asset.
     */
    static Drawable ground(Context context) {
        return new Ground(context);
    }

    private static final class Ground extends Drawable {
        private final Paint line = new Paint();
        private final int step;

        Ground(Context context) {
            step = dp(context, 30);
            line.setColor(0x0DFFFFFF);
            line.setStrokeWidth(Math.max(1f, dp(context, 1) / 2f));
        }

        @Override
        public void draw(Canvas canvas) {
            Rect bounds = getBounds();
            for (int x = bounds.left; x <= bounds.right; x += step) {
                canvas.drawLine(x, bounds.top, x, bounds.bottom, line);
            }
            for (int y = bounds.top; y <= bounds.bottom; y += step) {
                canvas.drawLine(bounds.left, y, bounds.right, y, line);
            }
        }

        @Override
        public void setAlpha(int value) {
        }

        @Override
        public void setColorFilter(ColorFilter filter) {
        }

        @Override
        public int getOpacity() {
            return PixelFormat.OPAQUE;
        }
    }

    /** A card: a section label and whatever the caller adds under it. */
    static LinearLayout card(Context context, String section) {
        LinearLayout card = plainCard(context, rounded(context, CARD, STROKE, 18));
        if (section != null && !section.isEmpty()) {
            card.addView(section(context, section));
        }
        return card;
    }

    /** A card with a green top edge, for the one card a screen is really about. */
    static LinearLayout accentCard(Context context, String section) {
        GradientDrawable base = rounded(context, CARD, STROKE, 18);
        GradientDrawable strip = new GradientDrawable();
        strip.setColor(ACCENT);
        strip.setCornerRadii(new float[]{dp(context, 18), dp(context, 18),
            dp(context, 18), dp(context, 18), 0, 0, 0, 0});
        LayerDrawable shape = new LayerDrawable(new Drawable[]{base, strip});
        shape.setLayerHeight(1, dp(context, 2));
        LinearLayout card = plainCard(context, shape);
        if (section != null && !section.isEmpty()) {
            card.addView(section(context, section));
        }
        return card;
    }

    /** A card with an amber left edge: something the person has to deal with. */
    static LinearLayout warningCard(Context context, String section) {
        GradientDrawable base = rounded(context, WARN_FILL, WARN_STROKE, 18);
        GradientDrawable strip = new GradientDrawable();
        strip.setColor(WARN);
        strip.setCornerRadii(new float[]{dp(context, 18), dp(context, 18), 0, 0, 0, 0,
            dp(context, 18), dp(context, 18)});
        LayerDrawable shape = new LayerDrawable(new Drawable[]{base, strip});
        shape.setLayerWidth(1, dp(context, 3));
        LinearLayout card = plainCard(context, shape);
        card.setPadding(dp(context, 19), dp(context, 18), dp(context, 18),
            dp(context, 16));
        if (section != null && !section.isEmpty()) {
            card.addView(warningSection(context, section));
        }
        return card;
    }

    private static LinearLayout plainCard(Context context, Drawable background) {
        LinearLayout card = new LinearLayout(context);
        card.setOrientation(LinearLayout.VERTICAL);
        card.setBackground(background);
        int pad = dp(context, 18);
        card.setPadding(pad, pad, pad, dp(context, 16));
        LinearLayout.LayoutParams params = new LinearLayout.LayoutParams(
            ViewGroup.LayoutParams.MATCH_PARENT, ViewGroup.LayoutParams.WRAP_CONTENT);
        params.bottomMargin = dp(context, 14);
        card.setLayoutParams(params);
        return card;
    }

    /** The small uppercase grey label that names what a card is for. */
    static TextView section(Context context, String label) {
        TextView view = text(context, label.toUpperCase(Locale.US), 11, DIM);
        view.setTypeface(Typeface.DEFAULT_BOLD);
        view.setLetterSpacing(0.16f);
        view.setPadding(0, 0, 0, dp(context, 10));
        return view;
    }

    /** The same label in amber, for a card that is a warning. */
    static TextView warningSection(Context context, String label) {
        TextView view = section(context, label);
        view.setTextColor(WARN);
        return view;
    }

    /** A second, fainter label under a section label: what the card's control decides. */
    static TextView subsection(Context context, String label) {
        TextView view = text(context, label.toUpperCase(Locale.US), 11, FAINT);
        view.setLetterSpacing(0.10f);
        view.setPadding(0, dp(context, 1), 0, dp(context, 6));
        return view;
    }

    // ---- text ----------------------------------------------------------

    static TextView text(Context context, String value, float size, int colour) {
        TextView view = new TextView(context);
        view.setText(value);
        view.setTextSize(size);
        view.setTextColor(colour);
        view.setLineSpacing(dp(context, 3), 1f);
        return view;
    }

    static TextView mono(Context context, String value, float size, int colour) {
        TextView view = text(context, value, size, colour);
        view.setTypeface(Typeface.MONOSPACE);
        return view;
    }

    static TextView body(Context context, String value, int colour) {
        TextView view = text(context, value, 14, colour);
        view.setPadding(0, dp(context, 8), 0, 0);
        return view;
    }

    /** One line of explanation under a control, in the dim colour. */
    static TextView caption(Context context, String value) {
        TextView view = text(context, value, 13, DIM);
        view.setPadding(0, dp(context, 10), 0, 0);
        return view;
    }

    /** A label on the left and a monospaced value on the right. */
    static LinearLayout line(Context context, String key, String value, int valueColour) {
        LinearLayout row = new LinearLayout(context);
        row.setOrientation(LinearLayout.HORIZONTAL);
        row.setGravity(Gravity.CENTER_VERTICAL);
        row.setPadding(0, dp(context, 9), 0, 0);
        TextView name = text(context, key, 15, DIM);
        row.addView(name, new LinearLayout.LayoutParams(
            ViewGroup.LayoutParams.WRAP_CONTENT, ViewGroup.LayoutParams.WRAP_CONTENT));
        TextView shown = mono(context, value, 14, valueColour);
        shown.setGravity(Gravity.END);
        row.addView(shown, new LinearLayout.LayoutParams(0,
            ViewGroup.LayoutParams.WRAP_CONTENT, 1f));
        return row;
    }

    // ---- rows, dots and checks -----------------------------------------

    /** A small filled circle. */
    static View dot(Context context, int colour) {
        View view = new View(context);
        view.setBackground(circle(colour));
        int size = dp(context, 8);
        view.setLayoutParams(new LinearLayout.LayoutParams(size, size));
        return view;
    }

    private static GradientDrawable circle(int colour) {
        GradientDrawable shape = new GradientDrawable();
        shape.setShape(GradientDrawable.OVAL);
        shape.setColor(colour);
        return shape;
    }

    /**
     * A status row: a coloured dot, a label, a monospaced value on the right, and a
     * hairline under it. The row keeps its value view so a live screen can rewrite it.
     */
    static final class Row extends LinearLayout {
        private final View dot;
        private final TextView shown;
        private final View rule;

        Row(Context context, int dotColour, String label, String value, int valueColour) {
            super(context);
            setOrientation(VERTICAL);
            LinearLayout line = new LinearLayout(context);
            line.setOrientation(HORIZONTAL);
            line.setGravity(Gravity.CENTER_VERTICAL);
            line.setPadding(0, dp(context, 13), 0, dp(context, 13));
            dot = Ui.dot(context, dotColour);
            line.addView(dot, new LinearLayout.LayoutParams(dp(context, 8), dp(context, 8)));
            TextView name = text(context, label, 15, TEXT);
            LinearLayout.LayoutParams nameParams = new LinearLayout.LayoutParams(
                ViewGroup.LayoutParams.WRAP_CONTENT, ViewGroup.LayoutParams.WRAP_CONTENT);
            nameParams.leftMargin = dp(context, 12);
            line.addView(name, nameParams);
            shown = mono(context, value, 14, valueColour);
            shown.setGravity(Gravity.END);
            line.addView(shown, new LinearLayout.LayoutParams(0,
                ViewGroup.LayoutParams.WRAP_CONTENT, 1f));
            addView(line);
            rule = hairline(context);
            addView(rule);
        }

        Row value(String text, int colour) {
            shown.setText(text);
            shown.setTextColor(colour);
            return this;
        }

        Row dot(int colour) {
            dot.setBackground(circle(colour));
            return this;
        }

        /** Drops the hairline, for the last row of a card. */
        Row end() {
            rule.setVisibility(GONE);
            return this;
        }
    }

    static Row row(Context context, int dotColour, String label, String value, int valueColour) {
        return new Row(context, dotColour, label, value, valueColour);
    }

    /** A green circle with a tick, and the sentence beside it. */
    static LinearLayout check(Context context, String text) {
        LinearLayout row = new LinearLayout(context);
        row.setOrientation(LinearLayout.HORIZONTAL);
        // The tick belongs on the first line of a paragraph that may run to three.
        row.setGravity(Gravity.TOP);
        row.setPadding(0, dp(context, 9), 0, 0);
        TextView mark = text(context, "\u2713", 12, ON_ACCENT);
        mark.setGravity(Gravity.CENTER);
        mark.setTypeface(Typeface.DEFAULT_BOLD);
        mark.setBackground(circle(ACCENT));
        int size = dp(context, 20);
        LinearLayout.LayoutParams markParams = new LinearLayout.LayoutParams(size, size);
        markParams.topMargin = dp(context, 1);
        row.addView(mark, markParams);
        TextView words = text(context, text, 14, TEXT);
        LinearLayout.LayoutParams params = new LinearLayout.LayoutParams(0,
            ViewGroup.LayoutParams.WRAP_CONTENT, 1f);
        params.leftMargin = dp(context, 12);
        row.addView(words, params);
        return row;
    }

    /** A bullet in a colour, for a list of things blocked or still to do. */
    static LinearLayout bullet(Context context, String mark, int markColour, String text) {
        LinearLayout row = new LinearLayout(context);
        row.setOrientation(LinearLayout.HORIZONTAL);
        row.setPadding(0, dp(context, 9), 0, 0);
        TextView sign = text(context, mark, 14, markColour);
        sign.setTypeface(Typeface.DEFAULT_BOLD);
        row.addView(sign, new LinearLayout.LayoutParams(
            ViewGroup.LayoutParams.WRAP_CONTENT, ViewGroup.LayoutParams.WRAP_CONTENT));
        TextView words = text(context, text, 14, TEXT);
        LinearLayout.LayoutParams params = new LinearLayout.LayoutParams(0,
            ViewGroup.LayoutParams.WRAP_CONTENT, 1f);
        params.leftMargin = dp(context, 10);
        row.addView(words, params);
        return row;
    }

    /** A bullet in the warning colour: something that is blocked. */
    static LinearLayout blocked(Context context, String text) {
        return bullet(context, "\u2014", WARN, text);
    }

    /** A bullet in the accent colour: the next thing to do. */
    static LinearLayout next(Context context, String text) {
        return bullet(context, "\u2192", ACCENT, text);
    }

    // ---- pill, chips, bar ----------------------------------------------

    /** The header's state label: a dot and a word in a rounded pill. */
    static final class Pill extends LinearLayout {
        private final View dot;
        private final TextView label;

        Pill(Context context, String text, int colour) {
            super(context);
            setOrientation(HORIZONTAL);
            setGravity(Gravity.CENTER_VERTICAL);
            setPadding(dp(context, 12), dp(context, 6), dp(context, 14), dp(context, 6));
            dot = dot(context, colour);
            label = mono(context, text, 12, colour);
            addView(dot, new LinearLayout.LayoutParams(dp(context, 8), dp(context, 8)));
            LinearLayout.LayoutParams params = new LinearLayout.LayoutParams(
                ViewGroup.LayoutParams.WRAP_CONTENT, ViewGroup.LayoutParams.WRAP_CONTENT);
            params.leftMargin = dp(context, 8);
            addView(label, params);
            set(text, colour);
        }

        void set(String text, int colour) {
            label.setText(text);
            label.setTextColor(colour);
            dot.setBackground(circle(colour));
            setBackground(rounded(getContext(), alpha(colour, 0x1F), alpha(colour, 0x66), 20));
        }
    }

    static Pill pill(Context context, String text, int colour) {
        return new Pill(context, text, colour);
    }

    /** One short rounded label, for the values a run is going to use. */
    static TextView chip(Context context, String text) {
        TextView chip = mono(context, text, 11, TEXT);
        chip.setSingleLine(true);
        chip.setAutoSizeTextTypeUniformWithConfiguration(8, 11, 1,
            android.util.TypedValue.COMPLEX_UNIT_SP);
        chip.setGravity(Gravity.CENTER);
        chip.setBackground(rounded(context, CARD_HIGH, STROKE, 14));
        chip.setPadding(dp(context, 11), dp(context, 7), dp(context, 11), dp(context, 7));
        return chip;
    }

    /** A row of chips, each with the same share of the width. */
    static LinearLayout chips(Context context, String... labels) {
        LinearLayout row = new LinearLayout(context);
        row.setOrientation(LinearLayout.HORIZONTAL);
        row.setPadding(0, dp(context, 4), 0, dp(context, 6));
        for (String label : labels) {
            TextView chip = chip(context, label);
            LinearLayout.LayoutParams params = new LinearLayout.LayoutParams(0,
                ViewGroup.LayoutParams.WRAP_CONTENT, 1f);
            params.rightMargin = dp(context, 6);
            row.addView(chip, params);
        }
        return row;
    }

    /** A progress bar: a track and a green fill, both rounded. */
    static final class Bar extends View {
        private final Paint track = new Paint(Paint.ANTI_ALIAS_FLAG);
        private final Paint fill = new Paint(Paint.ANTI_ALIAS_FLAG);
        private final RectF area = new RectF();
        private int percent;

        Bar(Context context, int heightDp) {
            super(context);
            track.setColor(0xFF2A2F31);
            fill.setColor(ACCENT);
            LinearLayout.LayoutParams params = new LinearLayout.LayoutParams(
                ViewGroup.LayoutParams.MATCH_PARENT, dp(context, heightDp));
            params.topMargin = dp(context, 12);
            setLayoutParams(params);
        }

        Bar percent(int percent) {
            this.percent = percent;
            invalidate();
            return this;
        }

        @Override
        protected void onDraw(Canvas canvas) {
            float radius = getHeight() / 2f;
            area.set(0, 0, getWidth(), getHeight());
            canvas.drawRoundRect(area, radius, radius, track);
            int width = Figures.barWidth(getWidth(), percent);
            if (width > 0) {
                area.set(0, 0, width, getHeight());
                canvas.drawRoundRect(area, radius, radius, fill);
            }
        }
    }

    static Bar bar(Context context) {
        return new Bar(context, 8);
    }

    /** The big figure at the top of the Status card, with its unit beside it. */
    static LinearLayout figure(Context context, String value, String unit) {
        LinearLayout row = new LinearLayout(context);
        row.setOrientation(LinearLayout.HORIZONTAL);
        row.setGravity(Gravity.BOTTOM);
        TextView big = text(context, value, 42, ACCENT);
        big.setTypeface(Typeface.DEFAULT_BOLD);
        big.setLetterSpacing(-0.02f);
        row.addView(big, new LinearLayout.LayoutParams(
            ViewGroup.LayoutParams.WRAP_CONTENT, ViewGroup.LayoutParams.WRAP_CONTENT));
        TextView caption = text(context, unit, 14, DIM);
        LinearLayout.LayoutParams params = new LinearLayout.LayoutParams(
            ViewGroup.LayoutParams.WRAP_CONTENT, ViewGroup.LayoutParams.WRAP_CONTENT);
        params.leftMargin = dp(context, 12);
        params.bottomMargin = dp(context, 7);
        row.addView(caption, params);
        return row;
    }

    // ---- controls ------------------------------------------------------

    /**
     * A segmented control: the labels in rows of `perRow`, the chosen one in green.
     * `solid` fills the chosen segment and darkens its text, which is how the two
     * primary pickers read in the mockups; the rest use the outlined treatment.
     */
    static LinearLayout segmented(Context context, String[] labels, int selected, int perRow,
                                  boolean solid, IntConsumer onPick) {
        LinearLayout column = new LinearLayout(context);
        column.setOrientation(LinearLayout.VERTICAL);
        column.setPadding(0, dp(context, 6), 0, dp(context, 2));
        int gap = dp(context, 8);
        for (int start = 0; start < labels.length; start += perRow) {
            LinearLayout row = new LinearLayout(context);
            row.setOrientation(LinearLayout.HORIZONTAL);
            if (start > 0) {
                LinearLayout.LayoutParams params = new LinearLayout.LayoutParams(
                    ViewGroup.LayoutParams.MATCH_PARENT, ViewGroup.LayoutParams.WRAP_CONTENT);
                params.topMargin = dp(context, 8);
                row.setLayoutParams(params);
            }
            int end = Math.min(start + perRow, labels.length);
            for (int index = start; index < end; index++) {
                LinearLayout.LayoutParams params = new LinearLayout.LayoutParams(0,
                    ViewGroup.LayoutParams.WRAP_CONTENT, 1f);
                if (index > start) {
                    params.leftMargin = gap;
                }
                row.addView(segment(context, labels[index], index == selected, index, solid,
                    onPick), params);
            }
            // The last row keeps the same item width as the rows above it.
            for (int index = end; index < start + perRow; index++) {
                View spacer = new View(context);
                LinearLayout.LayoutParams params = new LinearLayout.LayoutParams(0,
                    ViewGroup.LayoutParams.WRAP_CONTENT, 1f);
                params.leftMargin = gap;
                row.addView(spacer, params);
            }
            column.addView(row);
        }
        return column;
    }

    private static TextView segment(Context context, String label, boolean selected, int index,
                                    boolean solid, IntConsumer onPick) {
        TextView view = text(context, label, 13, DIM);
        view.setSingleLine(true);
        view.setAutoSizeTextTypeUniformWithConfiguration(9, 13, 1,
            android.util.TypedValue.COMPLEX_UNIT_SP);
        view.setGravity(Gravity.CENTER);
        view.setPadding(dp(context, 8), dp(context, 11), dp(context, 8), dp(context, 11));
        if (selected && solid) {
            view.setBackground(rounded(context, ACCENT, ACCENT, 14));
            view.setTextColor(ON_ACCENT);
            view.setTypeface(Typeface.DEFAULT_BOLD);
        } else if (selected) {
            view.setBackground(rounded(context, alpha(ACCENT, 0x24), ACCENT, 14));
            view.setTextColor(ACCENT);
        } else {
            view.setBackground(rounded(context, 0x00000000, STROKE, 14));
        }
        view.setOnClickListener(picked -> onPick.accept(index));
        return view;
    }

    /** A switch with a title and one line of explanation under it, in green when on. */
    static LinearLayout toggle(Context context, String title, String explanation, boolean checked,
                               CompoundButton.OnCheckedChangeListener listener) {
        LinearLayout row = new LinearLayout(context);
        row.setOrientation(LinearLayout.HORIZONTAL);
        row.setGravity(Gravity.CENTER_VERTICAL);
        row.setPadding(0, dp(context, 10), 0, dp(context, 4));

        LinearLayout words = new LinearLayout(context);
        words.setOrientation(LinearLayout.VERTICAL);
        words.addView(text(context, title, 15, TEXT));
        if (explanation != null && !explanation.isEmpty()) {
            words.addView(text(context, explanation, 12, DIM));
        }
        row.addView(words, new LinearLayout.LayoutParams(0,
            ViewGroup.LayoutParams.WRAP_CONTENT, 1f));

        Switch control = new Switch(context);
        int[][] states = {{android.R.attr.state_checked}, {}};
        control.setThumbTintList(new ColorStateList(states, new int[]{0xFFFFFFFF, FAINT}));
        // The platform draws the track at half alpha, so the tint is a lighter green than
        // the rest of the screen to come out looking like it.
        control.setTrackTintList(new ColorStateList(states, new int[]{0xFF74DF85, 0xFF2A2F31}));
        control.setChecked(checked);
        control.setOnCheckedChangeListener(listener);
        row.addView(control, new LinearLayout.LayoutParams(
            ViewGroup.LayoutParams.WRAP_CONTENT, ViewGroup.LayoutParams.WRAP_CONTENT));
        return row;
    }

    /** The one action a screen is about: a wide green button. */
    static TextView primaryButton(Context context, String label, View.OnClickListener listener) {
        TextView button = text(context, label, 20, ON_ACCENT);
        button.setTypeface(Typeface.DEFAULT_BOLD);
        button.setGravity(Gravity.CENTER);
        GradientDrawable shape = new GradientDrawable(GradientDrawable.Orientation.TOP_BOTTOM,
            new int[]{ACCENT, ACCENT_DEEP});
        shape.setCornerRadius(dp(context, 26));
        button.setBackground(shape);
        LinearLayout.LayoutParams params = new LinearLayout.LayoutParams(
            ViewGroup.LayoutParams.MATCH_PARENT, dp(context, 58));
        params.topMargin = dp(context, 12);
        button.setLayoutParams(params);
        button.setOnClickListener(listener);
        return button;
    }

    /** A button that is not the screen's point: outlined, quiet. */
    static TextView outlineButton(Context context, String label, View.OnClickListener listener) {
        TextView button = text(context, label, 14, TEXT);
        button.setGravity(Gravity.CENTER);
        button.setBackground(rounded(context, 0x00000000, STROKE, 16));
        button.setPadding(dp(context, 18), dp(context, 11), dp(context, 18), dp(context, 11));
        button.setOnClickListener(listener);
        return button;
    }

    /** A compact filled button, for a control that sits beside its own fields. */
    static TextView solidButton(Context context, String label, View.OnClickListener listener) {
        TextView button = text(context, label, 14, ON_ACCENT);
        button.setTypeface(Typeface.DEFAULT_BOLD);
        button.setGravity(Gravity.CENTER);
        button.setBackground(rounded(context, ACCENT, ACCENT, 12));
        button.setPadding(dp(context, 16), dp(context, 11), dp(context, 16), dp(context, 11));
        button.setOnClickListener(listener);
        return button;
    }

    static View divider(Context context) {
        View view = new View(context);
        view.setBackgroundColor(HAIRLINE);
        LinearLayout.LayoutParams params = new LinearLayout.LayoutParams(
            ViewGroup.LayoutParams.MATCH_PARENT, Math.max(1, dp(context, 1)));
        params.topMargin = dp(context, 14);
        params.bottomMargin = dp(context, 2);
        view.setLayoutParams(params);
        return view;
    }

    private static View hairline(Context context) {
        View view = new View(context);
        view.setBackgroundColor(HAIRLINE);
        view.setLayoutParams(new LinearLayout.LayoutParams(
            ViewGroup.LayoutParams.MATCH_PARENT, Math.max(1, dp(context, 1))));
        return view;
    }

    static GradientDrawable rounded(Context context, int fill, int stroke, float radiusDp) {
        GradientDrawable shape = new GradientDrawable();
        shape.setColor(fill);
        shape.setCornerRadius(dp(context, radiusDp));
        if (stroke != 0) {
            shape.setStroke(Math.max(1, dp(context, 1)), stroke);
        }
        return shape;
    }

    // ---- the bottom bar ------------------------------------------------

    /** One tab: a drawn glyph over its name, in green when it is the screen showing. */
    static final class Tab extends LinearLayout {
        private final Icon icon;
        private final TextView label;

        Tab(Context context, Icon.Kind kind, String text) {
            super(context);
            setOrientation(VERTICAL);
            setGravity(Gravity.CENTER_HORIZONTAL);
            setPadding(0, dp(context, 8), 0, dp(context, 6));
            icon = new Icon(context, kind);
            int pad = dp(context, 8);
            icon.setPadding(pad, pad, pad, pad);
            LinearLayout.LayoutParams iconParams = new LinearLayout.LayoutParams(
                dp(context, 22) + pad * 2, dp(context, 22) + pad * 2);
            addView(icon, iconParams);
            label = text(context, text, 11, FAINT);
            LinearLayout.LayoutParams params = new LinearLayout.LayoutParams(
                ViewGroup.LayoutParams.WRAP_CONTENT, ViewGroup.LayoutParams.WRAP_CONTENT);
            params.topMargin = dp(context, 3);
            addView(label, params);
        }

        void active(boolean on) {
            int colour = on ? ACCENT : FAINT;
            icon.tint(colour);
            label.setTextColor(colour);
            icon.setBackground(on ? rounded(getContext(), alpha(ACCENT, 0x1F), 0, 14) : null);
        }
    }

    /**
     * The five glyphs in the bottom bar, drawn as paths.
     *
     * <p>An icon font or a vector asset would be a dependency or a build step for five
     * shapes; this is one {@link Path} per tab and nothing to resolve at build time.
     */
    static final class Icon extends View {
        enum Kind { PLAY, SETTINGS, OVERLAY, TOOLS, STATUS }

        private final Kind kind;
        private final Paint stroke = new Paint(Paint.ANTI_ALIAS_FLAG);
        private final Path path = new Path();
        private final RectF box = new RectF();

        Icon(Context context, Kind kind) {
            super(context);
            this.kind = kind;
            stroke.setStyle(Paint.Style.STROKE);
            stroke.setStrokeWidth(Math.max(2f, dp(context, 1.6f)));
            stroke.setStrokeCap(Paint.Cap.ROUND);
            stroke.setStrokeJoin(Paint.Join.ROUND);
            stroke.setColor(FAINT);
        }

        void tint(int colour) {
            stroke.setColor(colour);
            invalidate();
        }

        @Override
        protected void onDraw(Canvas canvas) {
            float left = getPaddingLeft();
            float top = getPaddingTop();
            float right = getWidth() - getPaddingRight();
            float bottom = getHeight() - getPaddingBottom();
            float cx = (left + right) / 2f;
            float cy = (top + bottom) / 2f;
            float r = Math.min(right - left, bottom - top) / 2f;
            path.reset();
            switch (kind) {
                case PLAY -> {
                    path.moveTo(cx - r * 0.55f, cy - r * 0.9f);
                    path.lineTo(cx + r * 0.9f, cy);
                    path.lineTo(cx - r * 0.55f, cy + r * 0.9f);
                    path.close();
                }
                case SETTINGS -> {
                    canvas.drawCircle(cx, cy, r * 0.5f, stroke);
                    for (int tooth = 0; tooth < 8; tooth++) {
                        double angle = Math.toRadians(tooth * 45);
                        float from = r * 0.68f;
                        path.moveTo(cx + (float) Math.cos(angle) * from,
                            cy + (float) Math.sin(angle) * from);
                        path.lineTo(cx + (float) Math.cos(angle) * r * 0.95f,
                            cy + (float) Math.sin(angle) * r * 0.95f);
                    }
                }
                case OVERLAY -> {
                    box.set(cx - r, cy - r * 0.9f, cx + r * 0.5f, cy + r * 0.15f);
                    path.addRoundRect(box, dp(getContext(), 2), dp(getContext(), 2),
                        Path.Direction.CW);
                    box.set(cx - r * 0.5f, cy - r * 0.15f, cx + r, cy + r * 0.9f);
                    path.addRoundRect(box, dp(getContext(), 2), dp(getContext(), 2),
                        Path.Direction.CW);
                }
                case TOOLS -> {
                    path.moveTo(cx - r * 0.85f, cy + r * 0.85f);
                    path.lineTo(cx + r * 0.35f, cy - r * 0.35f);
                    box.set(cx + r * 0.15f, cy - r * 0.95f, cx + r * 0.95f, cy - r * 0.15f);
                    path.addArc(box, 200, 250);
                }
                case STATUS -> {
                    path.moveTo(cx - r, cy);
                    path.lineTo(cx - r * 0.4f, cy);
                    path.lineTo(cx - r * 0.1f, cy - r * 0.75f);
                    path.lineTo(cx + r * 0.25f, cy + r * 0.75f);
                    path.lineTo(cx + r * 0.55f, cy);
                    path.lineTo(cx + r, cy);
                }
                default -> {
                }
            }
            canvas.drawPath(path, stroke);
        }
    }
}
