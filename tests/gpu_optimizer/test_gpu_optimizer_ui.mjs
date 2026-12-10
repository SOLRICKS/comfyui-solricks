// SPDX-License-Identifier: MIT
// Copyright (c) 2026 SOLRICKS
// GPU Optimizer

import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import { test } from "node:test";
import { runInNewContext } from "node:vm";

const source = readFileSync(new URL("../../web/gpu_optimizer.js", import.meta.url), "utf8")
    .replace(/^import .*;$/m, "");
let extension;
runInNewContext(source, {
    app: { registerExtension: value => { extension = value; } },
    document: { createElement: () => ({ style: {} }) },
});

class Node {
    constructor() {
        this.widgets = [
            { name: "mode", value: "Optimize" },
            { name: "preview", value: "Disabled" },
            { name: "power_headroom_percent", value: 10, options: {} },
            { name: "precise_timing", value: true },
            { name: "attention_backend", value: "Preserve" },
            { name: "compile_mode", value: "Off" },
            { name: "collect_telemetry", value: false },
            { name: "power_temperature_limit_c", value: 75, options: {} },
            { name: "dry_run", value: false },
        ];
        this.inputs = [{ name: "model" }];
        this.size = [300, 240];
    }

    onNodeCreated() { this.created = true; }
    onConfigure() { this.configured = true; }
    onExecuted() { this.executed = true; }
    onConnectionsChange() { this.changed = true; }
    computeSize() { return [280, 220]; }
    setSize(size) { this.size = size; }
    setDirtyCanvas() {}
    addDOMWidget(name, type, element, options) {
        const widget = { name, type, element, options };
        this.widgets.push(widget);
        return widget;
    }
}

extension.beforeRegisterNodeDef(Node, { name: "GPUOptimizer" });

function createNode() {
    const node = new Node();
    node.onNodeCreated();
    return node;
}

const hiddenWidgets = node => [node.widgets[2], node.widgets[7], node.widgets[8]];
const footer = node => node.widgets.at(-1);

test("legacy power and dry run widgets are hidden without changing serialized order", () => {
    const node = createNode();
    assert.equal(node.created, true);
    assert.deepEqual(hiddenWidgets(node).map(w => w.value), [0, 82, false]);
    for (const widget of hiddenWidgets(node)) {
        assert.equal(widget.hidden, true);
        assert.equal(widget.options.hidden, true);
        assert.notEqual(widget.serialize, false);
    }
    assert.deepEqual(node.widgets.slice(0, -1).map(w => w.name), new Node().widgets.map(w => w.name));
    assert.equal(node.widgets[3].value, true);
    assert.equal(node.widgets[4].value, "Preserve");
});

test("model footer is read-only and not serialized", () => {
    const node = createNode();
    const widget = footer(node);
    assert.equal(widget.serialize, false);
    assert.equal(widget.options.serialize, false);
    assert.equal(widget.element.textContent, "Model: —");
    node.onExecuted({ gpu_optimizer_model: ["Krea 2"], gpu_optimizer_status: ["fusion=Krea 2; runtime probe pending"] });
    assert.equal(node.executed, true);
    assert.equal(widget.element.textContent, "Model: Krea 2");
    assert.equal(widget.element.title, "fusion=Krea 2; runtime probe pending");
});

test("loading an older workflow resets only hidden legacy values", () => {
    const node = createNode();
    node.widgets[2].value = 10;
    node.widgets[7].value = 75;
    node.widgets[8].value = true;
    node.widgets[4].value = "Adaptive dense";
    node.onConfigure({});
    assert.equal(node.configured, true);
    assert.deepEqual(hiddenWidgets(node).map(w => w.value), [0, 82, false]);
    assert.equal(node.widgets[4].value, "Adaptive dense");
    assert.equal(node.widgets.length, 10);
});

test("model connection changes reset stale text", () => {
    const node = createNode();
    node.onExecuted({ gpu_optimizer_model: ["FLUX.2", "FLUX.2"] });
    assert.equal(footer(node).element.textContent, "Model: FLUX.2");
    node.onConnectionsChange(1, 0);
    assert.equal(node.changed, true);
    assert.equal(footer(node).element.textContent, "Model: —");
});

test("extension is limited to GPU Optimizer", () => {
    class OtherNode {}
    extension.beforeRegisterNodeDef(OtherNode, { name: "OtherNode" });
    assert.equal(OtherNode.prototype.onNodeCreated, undefined);
});


test("frontend without DOM widgets keeps the original node working", () => {
    class OldNode extends Node {
        constructor() {
            super();
            this.addDOMWidget = undefined;
        }
    }
    extension.beforeRegisterNodeDef(OldNode, { name: "GPUOptimizer" });
    const node = new OldNode();
    node.onNodeCreated();
    node.onConfigure({});
    node.onExecuted({ gpu_optimizer_model: ["Krea 2"] });
    assert.equal(node.created, true);
    assert.equal(node.configured, true);
    assert.equal(node.executed, true);
    assert.equal(node.widgets.length, 9);
});

test("DOM widget failure does not interrupt the node lifecycle", () => {
    class BrokenDOMNode extends Node {
        addDOMWidget() { throw new Error("unsupported DOM widget"); }
    }
    extension.beforeRegisterNodeDef(BrokenDOMNode, { name: "GPUOptimizer" });
    const node = new BrokenDOMNode();
    assert.doesNotThrow(() => node.onNodeCreated());
    assert.doesNotThrow(() => node.onExecuted({ gpu_optimizer_model: ["FLUX.2"] }));
    assert.equal(node.executed, true);
    assert.equal(node.widgets.length, 9);
});

test("registration is idempotent and existing size is not reduced", () => {
    const previous = Node.prototype.onNodeCreated;
    extension.beforeRegisterNodeDef(Node, { name: "GPUOptimizer" });
    assert.equal(Node.prototype.onNodeCreated, previous);
    const node = createNode();
    node.onNodeCreated();
    assert.equal(node.widgets.length, 10);
    assert.equal(node.size[0], 300);
    assert.equal(node.size[1], 240);
});


test("frontend without extension registration can load the script", () => {
    assert.doesNotThrow(() => runInNewContext(source, { app: {} }));
});

test("a non-writable widget does not prevent other controls from being hidden", () => {
    const node = new Node();
    Object.defineProperty(node.widgets[2], "hidden", {
        set() { throw new Error("unsupported visibility setter"); },
    });
    assert.doesNotThrow(() => node.onNodeCreated());
    assert.equal(node.widgets[2].value, 0);
    assert.equal(node.widgets[7].hidden, true);
    assert.equal(node.widgets[8].hidden, true);
    assert.equal(footer(node).element.textContent, "Model: —");
});
