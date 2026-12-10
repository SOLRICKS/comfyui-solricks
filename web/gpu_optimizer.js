// SPDX-License-Identifier: MIT
// Copyright (c) 2026 SOLRICKS
// GPU Optimizer
// Local UI extension for model identification and legacy widget compatibility.

import { app } from "../../scripts/app.js";

const hiddenDefaults = {
    power_headroom_percent: 0,
    power_temperature_limit_c: 82,
    dry_run: false,
};
const modelLabels = new WeakMap();
const registered = new WeakSet();
let warned = false;

function optionalUI(fn) {
    try {
        return fn();
    } catch (error) {
        if (!warned) {
            warned = true;
            console.warn("[GPU Optimizer] Optional frontend UI unavailable", error);
        }
    }
}

function hideLegacyWidgets(node) {
    for (const widget of node.widgets ?? []) {
        if (!Object.prototype.hasOwnProperty.call(hiddenDefaults, widget.name)) continue;
        optionalUI(() => {
            widget.value = hiddenDefaults[widget.name];
            widget.hidden = true;
            widget.options ??= {};
            widget.options.hidden = true;
            widget.computeSize = () => [0, -4];
        });
    }
}

function showModel(node, output) {
    const label = modelLabels.get(node);
    if (!label) return;
    const names = output?.gpu_optimizer_model;
    const models = Array.isArray(names) ? [...new Set(names.filter(name => typeof name === "string" && name))] : [];
    const status = output?.gpu_optimizer_status;
    label.textContent = `Model: ${models.length ? models.join(" / ") : "—"}`;
    label.title = Array.isArray(status) && status.length
        ? status.join("\n") : "Model architecture appears after execution.";
    node.setDirtyCanvas?.(true, true);
}

if (typeof app?.registerExtension === "function") app.registerExtension({
    name: "SOLRICKS.GPUOptimizer",
    beforeRegisterNodeDef(nodeType, nodeData) {
        if (nodeData?.name !== "GPUOptimizer" || !nodeType?.prototype) return;
        const proto = nodeType.prototype;
        if (registered.has(proto)) return;
        registered.add(proto);
        const created = proto.onNodeCreated;
        const configured = proto.onConfigure;
        const executed = proto.onExecuted;
        const connections = proto.onConnectionsChange;

        proto.onNodeCreated = function (...args) {
            const result = created?.apply(this, args);
            optionalUI(() => hideLegacyWidgets(this));
            optionalUI(() => {
                if (typeof document === "undefined" || typeof this.addDOMWidget !== "function" || modelLabels.has(this)) return;
                const label = document.createElement("div");
                Object.assign(label.style, {
                    fontSize: "11px",
                    lineHeight: "16px",
                    color: "var(--input-text, #b8b8b8)",
                    opacity: "0.85",
                    whiteSpace: "nowrap",
                    overflow: "hidden",
                    textOverflow: "ellipsis",
                    padding: "0 4px",
                    boxSizing: "border-box",
                });
                const widget = this.addDOMWidget("gpu_optimizer_model_label", "custom", label, {
                    serialize: false,
                    hideOnZoom: true,
                    margin: 2,
					getMinHeight: () => 24,
					getMaxHeight: () => 24,
					getHeight: () => 24,
                });
                if (!widget) return;
                widget.serialize = false;
                modelLabels.set(this, label);
                showModel(this);
                const size = this.computeSize?.();
                if (size && this.size) this.setSize?.([Math.max(this.size[0], size[0]), Math.max(this.size[1], size[1])]);
            });
            return result;
        };

        proto.onConfigure = function (...args) {
            const result = configured?.apply(this, args);
            optionalUI(() => hideLegacyWidgets(this));
            optionalUI(() => showModel(this));
            return result;
        };

        proto.onExecuted = function (output) {
            const result = executed?.apply(this, arguments);
            optionalUI(() => showModel(this, output));
            return result;
        };

        proto.onConnectionsChange = function (type, slot) {
            const result = connections?.apply(this, arguments);
            if (type === 1 && this.inputs?.[slot]?.name === "model") optionalUI(() => showModel(this));
            return result;
        };
    },
});
