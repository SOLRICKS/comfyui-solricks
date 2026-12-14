// SPDX-License-Identifier: MIT
// Copyright (c) 2026 SOLRICKS

import { app } from "../../scripts/app.js";

const NODE = "Video Text Tracking";
const MIN_WIDTH = 350;
const FONT_SIZE = 11;
const LINE_HEIGHT = 15;
const PREVIEW_HEIGHT = 140;
const reports = new WeakMap();

function readResult(output) {
    const raw = output?.srx_report;
    const text = String(Array.isArray(raw) ? raw[0] ?? "" : raw ?? "");
    const pictures = Array.isArray(output?.srx_preview) ? output.srx_preview : [];
    const previews = pictures.filter(p => typeof p?.data === "string" &&
        p.data.startsWith("data:image/png;base64,") && p.data.length <= 2_000_000).slice(0, 2);
    return { text: text || "No tracking report returned.", previews };
}

function caption(preview) {
    return `${preview.label ?? "Tracking crop"} · ${preview.width} × ${preview.height}`;
}

function refresh(node, state) {
    const preferred = node.computeSize?.() ?? [MIN_WIDTH, 0];
    const width = Math.max(node.size?.[0] ?? 0, preferred[0], MIN_WIDTH);
    const height = Math.max(preferred[1], state.baseHeight + state.height + 10);
    node.setSize?.([width, height]);
    node.setDirtyCanvas?.(true, true);
}

function domReport(node, state) {
    const panel = document.createElement("div");
    Object.assign(panel.style, {
        display: "flex", flexDirection: "column", gap: "6px",
        padding: "5px 8px", boxSizing: "border-box",
        color: "#ffffff", fontSize: FONT_SIZE + "px", lineHeight: LINE_HEIGHT + "px",
        overflow: "hidden",
    });
    const description = document.createElement("pre");
    Object.assign(description.style, {
        margin: "0", font: `${FONT_SIZE}px/${LINE_HEIGHT}px ui-monospace, monospace`,
        color: "#ffffff", whiteSpace: "pre-wrap", overflowWrap: "anywhere",
        maxHeight: "225px", overflowY: "auto", userSelect: "text", flexShrink: "0",
    });
    const previews = document.createElement("div");
    Object.assign(previews.style, {
        display: "grid", gridTemplateColumns: "repeat(auto-fit, minmax(110px, 1fr))",
        gap: "6px", alignItems: "start",
    });
    panel.append(description, previews);
    const widget = node.addDOMWidget("tracking_report", "solricks_tracking_report", panel, {
        serialize: false,
        hideOnZoom: false,
        getMinHeight: () => state.height,
        getMaxHeight: () => state.height,
        getHeight: () => state.height,
        getValue: () => "",
        setValue: () => {},
    });
    if (!widget || (Array.isArray(node.widgets) && !node.widgets.includes(widget))) return null;

    function update(data) {
        description.textContent = data.text;
        previews.replaceChildren();
        for (const preview of data.previews) {
            const figure = document.createElement("figure");
            Object.assign(figure.style, { margin: "0", minWidth: "0" });
            const img = document.createElement("img");
            img.src = preview.data;
            img.alt = String(preview.label ?? "Tracking crop");
            Object.assign(img.style, {
                width: "100%", height: PREVIEW_HEIGHT + "px", objectFit: "contain",
                display: "block", background: "#171717", borderRadius: "3px",
            });
            const label = document.createElement("figcaption");
            label.textContent = caption(preview);
            figure.append(img, label);
            previews.append(figure);
        }
        const textHeight = Math.min(225, Math.max(LINE_HEIGHT, data.text.split("\n").length * LINE_HEIGHT));
        state.height = textHeight + 25 + (data.previews.length ? PREVIEW_HEIGHT + 30 : 0);
        const height = state.height + "px";
        panel.style.height = height;
        panel.style.setProperty("--comfy-widget-height", height);
        panel.style.setProperty("--comfy-widget-min-height", height);
        panel.style.setProperty("--comfy-widget-max-height", height);
    }
    return { widget, update };
}

function canvasReport(node, state) {
    const view = { text: "", images: [] };
    const widget = {
        name: "tracking_report",
        type: "custom",
        options: { serialize: false },
        value: "",
        computeSize: width => [width, state.height],
        draw(ctx, _, width, y) {
            ctx.save();
            ctx.fillStyle = "#ffffff";
            ctx.font = `${FONT_SIZE}px monospace`;
            ctx.textBaseline = "top";
            let top = y + 6;
            for (const line of view.text.split("\n")) {
                ctx.fillText(line, 10, top, width - 20);
                top += LINE_HEIGHT;
            }
            const cell = (width - 24) / Math.max(1, view.images.length);
            for (let i = 0; i < view.images.length; i++) {
                const { image, label } = view.images[i];
                const x = 10 + i * cell;
                if (image.complete && image.naturalWidth > 0) {
                    const ratio = Math.min((cell - 4) / image.naturalWidth, PREVIEW_HEIGHT / image.naturalHeight, 1);
                    ctx.drawImage(image, x, top, image.naturalWidth * ratio, image.naturalHeight * ratio);
                }
                ctx.fillText(label, x, top + PREVIEW_HEIGHT + 3, cell - 4);
            }
            ctx.restore();
        },
    };
    node.addCustomWidget(widget);
    return {
        widget,
        update(data) {
            view.text = data.text;
            view.images = data.previews.map(preview => {
                const image = new Image();
                image.onload = () => node.setDirtyCanvas?.(true, true);
                image.src = preview.data;
                return { image, label: caption(preview) };
            });
            state.height = view.text.split("\n").length * LINE_HEIGHT + 20 +
                (view.images.length ? PREVIEW_HEIGHT + 25 : 0);
        },
    };
}

function reportFor(node) {
    const first = reports.get(node);
    if (first) return first;
    const state = { baseHeight: node.computeSize?.()?.[1] ?? 295, height: 40 };
    let view = null;
    if (typeof node.addDOMWidget === "function") {
        try {
            view = domReport(node, state);
        } catch (error) {
            console.warn("[SOLRICKS] Video Text Tracking DOM widget unavailable", error);
        }
    }
    if (!view && typeof node.addCustomWidget === "function") view = canvasReport(node, state);
    if (!view) return null;
    Object.assign(state, view);
    reports.set(node, state);
    state.update({ text: "Tracking report appears after execution.", previews: [] });
    refresh(node, state);
    return state;
}

function updateReport(node, output) {
    const state = reportFor(node);
    if (state) {
        state.update(readResult(output));
        refresh(node, state);
    }
}

app.registerExtension({
    name: "solricks.video_text_tracking",
    nodeCreated(node) {
        if (node.comfyClass !== NODE) return;
        const previous = node.onExecuted;
        node.onExecuted = function (output) {
            const result = previous?.apply(this, arguments);
            updateReport(this, output);
            return result;
        };
        // Create the widget before the graph is attached; the frontend owns its layout.
        reportFor(node);
    },
    loadedGraphNode(node) {
        if (node.comfyClass !== NODE) return;
        const index = node.outputs?.findIndex(output => output.name === "Status");
        if (index >= 0 && typeof node.removeOutput === "function") node.removeOutput(index);
        reportFor(node);
    },
});
