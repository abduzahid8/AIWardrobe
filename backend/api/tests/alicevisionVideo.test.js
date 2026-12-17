/** @jest-environment node */
import fs from "node:fs";
import http from "node:http";
import path from "node:path";
import { createRequire } from "node:module";

const localRequire = createRequire(path.resolve(process.cwd(), "package.json"));

function requireFromWorkspace(pkgName) {
    try {
        return localRequire(pkgName);
    } catch {
        const searchRoots = [
            path.resolve(process.cwd(), "node_modules"),
            ...(process.env.NODE_PATH ? process.env.NODE_PATH.split(path.delimiter).filter(Boolean) : []),
            "/Users/v.zahid/AIWardrobe/node_modules",
        ];
        for (const root of searchRoots) {
            const candidate = path.join(root, pkgName);
            if (fs.existsSync(candidate)) {
                return localRequire(candidate);
            }
        }
        throw new Error(`Could not resolve package '${pkgName}'`);
    }
}

const ts = requireFromWorkspace("typescript");
const express = requireFromWorkspace("express");
const FormData = requireFromWorkspace("form-data");

const ROUTE_PATH = path.resolve(process.cwd(), "backend/api/routes/alicevision.js");

function loadAliceVisionRouter({
    alicevisionUrl = "http://alicevision.test:5050",
    authImpl,
    limiterImpl,
    axiosPostImpl,
    axiosGetImpl,
    multerMode = "valid-file",
} = {}) {
    process.env.ALICEVISION_URL = alicevisionUrl;

    const authCalls = [];
    const limiterCalls = [];

    const authenticateToken = authImpl || ((req, _res, next) => {
        authCalls.push(req.path);
        req.user = { id: "user-123", email: "user@test.local" };
        next();
    });

    const aiLimiter = limiterImpl || ((req, _res, next) => {
        limiterCalls.push(req.path);
        next();
    });

    const axiosMock = {
        post: axiosPostImpl || (async () => ({ data: { success: true } })),
        get: axiosGetImpl || (async () => ({ data: { status: "ok" } })),
    };

    const tempFilesCreated = [];
    const multerMock = () => ({
        fields: () => (req, _res, next) => {
            if (multerMode === "error") {
                return next(new Error("File too large"));
            }
            if (multerMode === "empty-file") {
                req.files = {
                    video: [
                        {
                            originalname: "empty.mp4",
                            mimetype: "video/mp4",
                            size: 0,
                            buffer: Buffer.alloc(0),
                        },
                    ],
                };
                req.body = { mode: "local" };
                return next();
            }
            if (multerMode === "disk-file") {
                const tmpPath = path.join("/tmp", `av_test_upload_${Date.now()}_${Math.random().toString(16).slice(2)}.mp4`);
                fs.writeFileSync(tmpPath, Buffer.from("fake-mp4-bytes"));
                tempFilesCreated.push(tmpPath);
                req.files = {
                    video: [
                        {
                            originalname: "closet.mov",
                            mimetype: "video/quicktime",
                            size: 14,
                            path: tmpPath,
                        },
                    ],
                };
                req.body = { mode: "hybrid", maxKeyframes: "18" };
                return next();
            }
            req.files = {
                video: [
                    {
                        originalname: "closet.mp4",
                        mimetype: "video/mp4",
                        size: 16,
                        buffer: Buffer.from("fake-video-bytes"),
                    },
                ],
            };
            req.body = { mode: "local", maxKeyframes: "12" };
            return next();
        },
    });
    multerMock.diskStorage = () => ({});

    const source = fs.readFileSync(ROUTE_PATH, "utf8");
    const compiled = ts.transpileModule(source, {
        compilerOptions: {
            module: ts.ModuleKind.CommonJS,
            target: ts.ScriptTarget.ES2022,
            esModuleInterop: true,
        },
    }).outputText;

    const moduleObj = { exports: {} };
    const customRequire = (name) => {
        if (name === "express") return express;
        if (name === "axios") return { __esModule: true, default: axiosMock, ...axiosMock };
        if (name === "multer") return { __esModule: true, default: multerMock };
        if (name === "form-data") return { __esModule: true, default: FormData };
        if (name === "fs") return fs;
        if (name === "os") return localRequire("node:os");
        if (name === "path") return path;
        if (name.includes("middleware/auth")) return { authenticateToken };
        if (name.includes("middleware/rateLimit")) return { aiLimiter };
        if (name.includes("utils/logger")) {
            return {
                __esModule: true,
                default: {
                    debug: () => {},
                    info: () => {},
                    warn: () => {},
                    error: () => {},
                },
            };
        }
        return localRequire(name);
    };

    new Function("require", "exports", "module", compiled)(customRequire, moduleObj.exports, moduleObj);
    const router = moduleObj.exports.default || moduleObj.exports;
    return { router, authCalls, limiterCalls, axiosMock, tempFilesCreated };
}

function httpRequest(targetUrl, { method = "GET", headers = {}, body } = {}) {
    return new Promise((resolve, reject) => {
        const parsed = new URL(targetUrl);
        const req = http.request(
            {
                hostname: parsed.hostname,
                port: parsed.port,
                path: parsed.pathname + parsed.search,
                method,
                headers,
            },
            (res) => {
                const chunks = [];
                res.on("data", (c) => chunks.push(c));
                res.on("end", () => {
                    const text = Buffer.concat(chunks).toString("utf8");
                    resolve({
                        status: res.statusCode,
                        headers: res.headers,
                        text,
                        json: async () => JSON.parse(text),
                    });
                });
            }
        );
        req.on("error", reject);
        if (body !== undefined) {
            req.write(body);
        }
        req.end();
    });
}

async function withServer(router, fn) {
    const app = express();
    app.use(express.json({ limit: "5mb" }));
    app.use("/alicevision", router);

    const server = http.createServer(app);
    await new Promise((resolve) => server.listen(0, "127.0.0.1", resolve));
    const { port } = server.address();
    const baseUrl = `http://127.0.0.1:${port}`;
    try {
        return await fn(baseUrl);
    } finally {
        await new Promise((resolve) => server.close(resolve));
    }
}

describe("AliceVision Express Router (/alicevision/*)", () => {
    test("POST /alicevision/digitize-frames enforces authenticateToken and aiLimiter", async () => {
        const { router: unauthRouter } = loadAliceVisionRouter({
            authImpl: (_req, res) => res.status(401).json({ error: "Authentication required" }),
        });
        await withServer(unauthRouter, async (baseUrl) => {
            const resp = await httpRequest(`${baseUrl}/alicevision/digitize-frames`, {
                method: "POST",
                headers: { "content-type": "application/json" },
                body: JSON.stringify({ frames: ["AA=="] }),
            });
            expect(resp.status).toBe(401);
        });

        const { router: limitedRouter } = loadAliceVisionRouter({
            limiterImpl: (_req, res) => res.status(429).json({ error: "Rate limit exceeded" }),
        });
        await withServer(limitedRouter, async (baseUrl) => {
            const resp = await httpRequest(`${baseUrl}/alicevision/digitize-frames`, {
                method: "POST",
                headers: { "content-type": "application/json" },
                body: JSON.stringify({ frames: ["AA=="] }),
            });
            expect(resp.status).toBe(429);
        });
    });

    test("POST /alicevision/digitize-frames validates input before proxying", async () => {
        const calls = [];
        const { router } = loadAliceVisionRouter({
            axiosPostImpl: async (...args) => {
                calls.push(args);
                return { data: { success: true, items: [] } };
            },
        });

        const invalidPayloads = [
            {},
            { frames: [] },
            { frames: [""] },
            { frames: ["AA=="], timestampsMs: [0, 500] },
            { frames: ["AA=="], timestampsMs: [-5] },
            { frames: ["AA=="], mode: "bogus" },
            { frames: ["AA=="], maxKeyframes: 0 },
            { frames: ["AA=="], maxKeyframes: 99 },
        ];

        await withServer(router, async (baseUrl) => {
            for (const body of invalidPayloads) {
                const resp = await httpRequest(`${baseUrl}/alicevision/digitize-frames`, {
                    method: "POST",
                    headers: { "content-type": "application/json" },
                    body: JSON.stringify(body),
                });
                expect(resp.status).toBe(400);
            }
        });
        expect(calls).toHaveLength(0);
    });

    test("POST /alicevision/digitize-frames proxies valid frames and preserves upstream response", async () => {
        const seen = [];
        const sampleResult = {
            success: true,
            items: [
                {
                    trackId: 1,
                    category: "Shirt",
                    section: "tops",
                    specificType: "oxford shirt",
                    color: "white",
                    colorHex: "#F5F5F5",
                    pattern: "solid",
                    confidence: 0.92,
                    bbox: [0.2, 0.15, 0.3, 0.5],
                    cropDataUrl: "data:image/jpeg;base64,AA==",
                    framesDetected: 2,
                },
            ],
            stats: { framesSampled: 2, keyframesAnalyzed: 2, rawDetections: 2, duplicatesMerged: 1 },
        };

        const { router, authCalls, limiterCalls } = loadAliceVisionRouter({
            axiosPostImpl: async (url, payload, config) => {
                seen.push({ url, payload, config });
                return { data: sampleResult };
            },
        });

        await withServer(router, async (baseUrl) => {
            const resp = await httpRequest(`${baseUrl}/alicevision/digitize-frames`, {
                method: "POST",
                headers: { "content-type": "application/json" },
                body: JSON.stringify({
                    frames: ["data:image/jpeg;base64,AA==", "data:image/jpeg;base64,BB=="],
                    timestampsMs: [0, 800],
                    mode: "hybrid",
                    maxKeyframes: 16,
                }),
            });
            expect(resp.status).toBe(200);
            const data = await resp.json();
            expect(data).toEqual(sampleResult);
        });

        expect(authCalls).toContain("/digitize-frames");
        expect(limiterCalls).toContain("/digitize-frames");
        expect(seen).toHaveLength(1);
        expect(seen[0].url).toBe("http://alicevision.test:5050/digitize-frames");
        expect(seen[0].payload).toEqual({
            frames: ["data:image/jpeg;base64,AA==", "data:image/jpeg;base64,BB=="],
            timestampsMs: [0, 800],
            mode: "hybrid",
            maxKeyframes: 16,
        });
        expect(seen[0].config.timeout).toBe(180000);
    });

    test("POST /alicevision/digitize-video supports JSON videoPath and validates invalid requests", async () => {
        const seen = [];
        const { router, authCalls, limiterCalls } = loadAliceVisionRouter({
            axiosPostImpl: async (url, payload) => {
                seen.push({ url, payload });
                return { data: { success: true, items: [], stats: { framesSampled: 5 } } };
            },
        });

        await withServer(router, async (baseUrl) => {
            const bad = await httpRequest(`${baseUrl}/alicevision/digitize-video`, {
                method: "POST",
                headers: { "content-type": "application/json" },
                body: JSON.stringify({ videoPath: "" }),
            });
            expect(bad.status).toBe(400);

            const badMode = await httpRequest(`${baseUrl}/alicevision/digitize-video`, {
                method: "POST",
                headers: { "content-type": "application/json" },
                body: JSON.stringify({ videoPath: "/tmp/closet.mp4", mode: "invalid" }),
            });
            expect(badMode.status).toBe(400);

            const ok = await httpRequest(`${baseUrl}/alicevision/digitize-video`, {
                method: "POST",
                headers: { "content-type": "application/json" },
                body: JSON.stringify({ videoPath: "/tmp/closet.mp4", mode: "local", maxKeyframes: 20 }),
            });
            expect(ok.status).toBe(200);
            const json = await ok.json();
            expect(json.success).toBe(true);
        });

        expect(authCalls).toContain("/digitize-video");
        expect(limiterCalls).toContain("/digitize-video");
        expect(seen).toHaveLength(1);
        expect(seen[0]).toEqual({
            url: "http://alicevision.test:5050/digitize-video",
            payload: { videoPath: "/tmp/closet.mp4", mode: "local", maxKeyframes: 20 },
        });
    });

    test("POST /alicevision/digitize-video forwards multipart uploads and cleans up temp files", async () => {
        const seen = [];
        const { router, tempFilesCreated } = loadAliceVisionRouter({
            multerMode: "disk-file",
            axiosPostImpl: async (url, payload, config) => {
                seen.push({ url, isForm: payload instanceof FormData, headers: config.headers });
                return { data: { success: true, items: [{ trackId: 1 }], stats: { uniqueItems: 1 } } };
            },
        });

        await withServer(router, async (baseUrl) => {
            const resp = await httpRequest(`${baseUrl}/alicevision/digitize-video`, {
                method: "POST",
                headers: { "content-type": "multipart/form-data; boundary=----TestBoundary" },
                body: "------TestBoundary--\r\n",
            });
            expect(resp.status).toBe(200);
            const data = await resp.json();
            expect(data.success).toBe(true);
            expect(data.items).toHaveLength(1);
        });

        expect(seen).toHaveLength(1);
        expect(seen[0].url).toBe("http://alicevision.test:5050/digitize-video");
        expect(seen[0].isForm).toBe(true);
        expect(String(seen[0].headers["content-type"])).toContain("multipart/form-data");
        expect(tempFilesCreated).toHaveLength(1);
        expect(fs.existsSync(tempFilesCreated[0])).toBe(false);
    });

    test("POST /alicevision/digitize-video rejects empty multipart upload and upstream 4xx propagates", async () => {
        const { router: emptyRouter } = loadAliceVisionRouter({ multerMode: "empty-file" });
        await withServer(emptyRouter, async (baseUrl) => {
            const resp = await httpRequest(`${baseUrl}/alicevision/digitize-video`, {
                method: "POST",
                headers: { "content-type": "multipart/form-data; boundary=----EmptyBoundary" },
                body: "------EmptyBoundary--\r\n",
            });
            expect(resp.status).toBe(400);
        });

        const { router: errRouter } = loadAliceVisionRouter({
            axiosPostImpl: async () => {
                const err = new Error("Bad input");
                err.response = { status: 422, data: { detail: "Corrupt frames" } };
                throw err;
            },
        });
        await withServer(errRouter, async (baseUrl) => {
            const resp = await httpRequest(`${baseUrl}/alicevision/digitize-frames`, {
                method: "POST",
                headers: { "content-type": "application/json" },
                body: JSON.stringify({ frames: ["AA=="] }),
            });
            expect(resp.status).toBe(422);
            const body = await resp.json();
            expect(body.error).toBe("Corrupt frames");
        });
    });

    test("Legacy /alicevision/health, /keyframe, /segment, /lighting, and /process remain intact", async () => {
        const seenEndpoints = [];
        const { router } = loadAliceVisionRouter({
            axiosGetImpl: async (url) => {
                seenEndpoints.push(url);
                return { data: { status: "ok", mode: "local" } };
            },
            axiosPostImpl: async (url) => {
                seenEndpoints.push(url);
                if (url.endsWith("/keyframe")) return { data: { bestFrameIndex: 1, success: true } };
                if (url.endsWith("/segment")) return { data: { success: true, confidence: 0.9, items: [] } };
                if (url.endsWith("/lighting")) return { data: { success: true, normalizedImage: "data:image/jpeg;base64,CC==" } };
                if (url.endsWith("/process")) {
                    return {
                        data: {
                            success: true,
                            finalImage: "data:image/jpeg;base64,DD==",
                            processingSteps: ["quality_keyframe_selection", "foreground_segmentation"],
                        },
                    };
                }
                return { data: { success: true } };
            },
        });

        await withServer(router, async (baseUrl) => {
            const health = await httpRequest(`${baseUrl}/alicevision/health`);
            expect(health.status).toBe(200);
            const healthJson = await health.json();
            expect(healthJson.status).toBe("connected");
            expect(healthJson.endpoints).toContain("/alicevision/digitize-video");
            expect(healthJson.endpoints).toContain("/alicevision/digitize-frames");
            expect(healthJson.endpoints).toContain("/alicevision/keyframe");

            const kf = await httpRequest(`${baseUrl}/alicevision/keyframe`, {
                method: "POST",
                headers: { "content-type": "application/json" },
                body: JSON.stringify({ frames: ["AA==", "BB=="] }),
            });
            expect(kf.status).toBe(200);
            expect((await kf.json()).bestFrameIndex).toBe(1);

            const seg = await httpRequest(`${baseUrl}/alicevision/segment`, {
                method: "POST",
                headers: { "content-type": "application/json" },
                body: JSON.stringify({ image: "AA==" }),
            });
            expect(seg.status).toBe(200);

            const light = await httpRequest(`${baseUrl}/alicevision/lighting`, {
                method: "POST",
                headers: { "content-type": "application/json" },
                body: JSON.stringify({ image: "AA==" }),
            });
            expect(light.status).toBe(200);

            const proc = await httpRequest(`${baseUrl}/alicevision/process`, {
                method: "POST",
                headers: { "content-type": "application/json" },
                body: JSON.stringify({ frames: ["AA==", "BB=="] }),
            });
            expect(proc.status).toBe(200);
            expect((await proc.json()).processingSteps).toHaveLength(2);
        });

        expect(seenEndpoints).toEqual([
            "http://alicevision.test:5050/health",
            "http://alicevision.test:5050/keyframe",
            "http://alicevision.test:5050/segment",
            "http://alicevision.test:5050/lighting",
            "http://alicevision.test:5050/process",
        ]);
    });
});
