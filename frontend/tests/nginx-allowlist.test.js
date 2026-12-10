// node --test frontend/tests/  (no build step, no dependencies)
//
// nginx serves frontend/ straight from a volume, and `dev.ps1 phone` puts it on the
// internet. Only the files the page loads may be reachable: nginx.conf, tests/ and
// notes such as a CLAUDE.md must 404. This test reads the allowlist regex from
// nginx.conf and checks it against every file in the directory.
const { test } = require("node:test");
const assert = require("node:assert/strict");
const fs = require("node:fs");
const path = require("node:path");

const FRONTEND = path.join(__dirname, "..");
const conf = fs.readFileSync(path.join(FRONTEND, "nginx.conf"), "utf8");

/** The regex of the one `location ~ …` block that serves static files, or null. */
function allowlist() {
    const m = conf.match(/^\s*location\s+~\s+(\S+)\s*\{[^}]*\broot\b/m);
    return m ? new RegExp(m[1]) : null;
}

/** Every file under frontend/, as the URL path nginx would see. */
function urlPaths(dir = FRONTEND, prefix = "/") {
    return fs.readdirSync(dir, { withFileTypes: true }).flatMap((e) =>
        e.isDirectory() ? urlPaths(path.join(dir, e.name), `${prefix}${e.name}/`) : [`${prefix}${e.name}`],
    );
}

/** What the page loads: <script src>, <link href>, and the AudioWorklet module. */
function pageAssets() {
    const html = fs.readFileSync(path.join(FRONTEND, "index.html"), "utf8");
    const app = fs.readFileSync(path.join(FRONTEND, "app.js"), "utf8");
    const refs = [...html.matchAll(/(?:src|href)="([^":]+)"/g), ...app.matchAll(/addModule\("([^"]+)"/g)];
    return ["/index.html", ...refs.map((m) => `/${m[1]}`)];
}

test("nginx.conf serves static files through one allowlist location, everything else 404s", () => {
    assert.ok(allowlist(), "no `location ~ <regex> { root … }` block in nginx.conf");
    assert.match(conf, /location\s+\/\s*\{\s*return\s+404;/, "the catch-all `location /` must return 404");
});

test("every file the page loads is allowed", () => {
    const allowed = allowlist();
    for (const p of pageAssets()) assert.ok(allowed?.test(p), `${p} is loaded by the page but not allowed`);
});

test("config, tests and notes are not reachable", () => {
    const allowed = allowlist();
    const extra = ["/CLAUDE.md", "/tests/x.js", "/.env", "/nginx.conf"];
    const page = new Set(pageAssets());
    for (const p of [...urlPaths(), ...extra].filter((p) => !page.has(p))) {
        assert.ok(!allowed?.test(p), `${p} would be served`);
    }
});
