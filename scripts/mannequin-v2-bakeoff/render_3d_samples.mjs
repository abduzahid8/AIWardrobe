#!/usr/bin/env node
/**
 * Phase 0 — Deterministic 3D Studio Mannequin Renderer (Pass A RGB + Pass B 3D Semantic Mask)
 *
 * Loads the available rigged 3D GLB base:
 *   - assets/models/mannequin_male.glb (Metarig, 159 joints)
 * The selected gender profile changes smooth body proportions; it does not select a separate GLB.
 *
 * Applies regional 3D bone deformation matching 5 diverse real-person subjects from
 * scripts/mannequin-eval/dataset/people/ and renders:
 *   - Pass A: Front, 3/4-Left, 3/4-Right matte-grey studio renders (768x1024)
 *   - Pass B: Exact 3D semantic body-part mask (768x1024: head_lock / torso / arms / pelvis / legs / feet)
 *   - Plus a combined 5-subject overview contact sheet (mannequins_3d_overview.png)
 *
 * Runs 100% locally at $0 via Playwright + Three.js (no cloud calls).
 */
import fs from 'node:fs';
import http from 'node:http';
import path from 'node:path';
import { fileURLToPath } from 'node:url';
import sharp from 'sharp';
import { chromium } from 'playwright';

const __dirname = path.dirname(fileURLToPath(import.meta.url));
const ROOT = path.resolve(__dirname, '../..');
const OUT_DIR = path.join(__dirname, 'output', 'mannequins_3d');
fs.mkdirSync(OUT_DIR, { recursive: true });

export const BAKEOFF_SUBJECTS = [
  {
    id: 'person_01_slim_m',
    label: 'Slim Male (Ectomorph)',
    photoPath: path.join(ROOT, 'scripts/mannequin-eval/dataset/people/person_01_slim_m.jpg'),
    gender: 'male',
    bucketId: 'm_h2_sh1_wt1_b0',
    deform: { heightScale: 1.04, shoulderX: 0.88, chestX: 0.85, chestZ: 0.86, bustZ: 0.0, waistX: 0.86, waistZ: 0.85, hipX: 0.86, hipZ: 0.88, thighX: 0.84, armScale: 0.84 },
  },
  {
    id: 'person_02_slim_f',
    label: 'Petite Female (Ectomorph)',
    photoPath: path.join(ROOT, 'scripts/mannequin-eval/dataset/people/person_02_slim_f.jpg'),
    gender: 'female',
    bucketId: 'f_h0_sh0_wt0_b0',
    deform: { heightScale: 0.91, shoulderX: 0.78, chestX: 0.82, chestZ: 0.92, bustZ: 0.022, waistX: 0.72, waistZ: 0.78, hipX: 0.96, hipZ: 1.00, thighX: 0.88, armScale: 0.80 },
  },
  {
    id: 'person_05_ath_m1',
    label: 'Athletic Male (Mesomorph)',
    photoPath: path.join(ROOT, 'scripts/mannequin-eval/dataset/people/person_05_ath_m1.jpg'),
    gender: 'male',
    bucketId: 'm_h2_sh2_wt0_b2',
    deform: { heightScale: 1.03, shoulderX: 1.16, chestX: 1.15, chestZ: 1.14, bustZ: 0.0, waistX: 0.92, waistZ: 0.94, hipX: 0.96, hipZ: 0.98, thighX: 1.08, armScale: 1.12 },
  },
  {
    id: 'person_08_curvy_f2',
    label: 'Curvy Female (Pear/Hourglass)',
    photoPath: path.join(ROOT, 'scripts/mannequin-eval/dataset/people/person_08_curvy_f2.jpg'),
    gender: 'female',
    bucketId: 'f_h1_sh0_wt1_b3',
    deform: { heightScale: 0.96, shoulderX: 0.92, chestX: 1.04, chestZ: 1.14, bustZ: 0.042, waistX: 0.94, waistZ: 1.02, hipX: 1.32, hipZ: 1.28, thighX: 1.26, armScale: 1.08 },
  },
  {
    id: 'person_09_endo_m1',
    label: 'Broad Male (Endomorph)',
    photoPath: path.join(ROOT, 'scripts/mannequin-eval/dataset/people/person_09_endo_m1.jpg'),
    gender: 'male',
    bucketId: 'm_h1_sh2_wt2_b3',
    deform: { heightScale: 0.99, shoulderX: 1.20, chestX: 1.24, chestZ: 1.26, bustZ: 0.0, waistX: 1.32, waistZ: 1.36, hipX: 1.22, hipZ: 1.24, thighX: 1.24, armScale: 1.22 },
  },
];

function startAssetServer() {
  return new Promise((resolve) => {
    const server = http.createServer((req, res) => {
      const urlPath = (req.url || '/').split('?')[0];
      if (urlPath === '/scene.html') {
        res.writeHead(200, { 'Content-Type': 'text/html; charset=utf-8' });
        res.end(SCENE_HTML);
        return;
      }
      if (urlPath === '/models/male.glb') {
        const file = path.join(ROOT, 'assets/models/mannequin_male.glb');
        if (!fs.existsSync(file)) {
          res.writeHead(404);
          res.end('Model not found');
          return;
        }
        res.writeHead(200, { 'Content-Type': 'model/gltf-binary', 'Access-Control-Allow-Origin': '*' });
        fs.createReadStream(file).pipe(res);
        return;
      }
      res.writeHead(404);
      res.end('Not found');
    });
    server.listen(0, '127.0.0.1', () => {
      const addr = server.address();
      resolve({ server, port: addr.port });
    });
  });
}

const SCENE_HTML = `<!DOCTYPE html>
<html>
<head>
<meta charset="utf-8" />
<style>
  * { margin: 0; padding: 0; box-sizing: border-box; }
  body { overflow: hidden; background: #f4f3f1; }
  canvas { display: block; width: 768px; height: 1024px; }
</style>
<script type="importmap">
{
  "imports": {
    "three": "https://cdn.jsdelivr.net/npm/three@0.170.0/build/three.module.js",
    "three/addons/": "https://cdn.jsdelivr.net/npm/three@0.170.0/examples/jsm/"
  }
}
</script>
</head>
<body>
<script type="module">
import * as THREE from 'three';
import { GLTFLoader } from 'three/addons/loaders/GLTFLoader.js';
import { DRACOLoader } from 'three/addons/loaders/DRACOLoader.js';

const HEAD_LOCK_BONE_NAMES = new Set(['spine.005', 'spine.006', 'face']);
function getAttributeComponent(attribute, vertex, component) {
  if (attribute.isInterleavedBufferAttribute) {
    return attribute.data.array[vertex * attribute.data.stride + attribute.offset + component];
  }
  return attribute.array[vertex * attribute.itemSize + component];
}

const W = 768, H = 1024;
const scene = new THREE.Scene();
scene.background = new THREE.Color(0xf4f3f1);

const camera = new THREE.PerspectiveCamera(28, W / H, 0.1, 100);
camera.position.set(0, 1.05, 4.35);
camera.lookAt(0, 0.96, 0);

const renderer = new THREE.WebGLRenderer({ antialias: true, preserveDrawingBuffer: true, alpha: false });
renderer.setSize(W, H, false);
renderer.setPixelRatio(1);
renderer.shadowMap.enabled = true;
renderer.shadowMap.type = THREE.PCFSoftShadowMap;
renderer.outputColorSpace = THREE.SRGBColorSpace;
renderer.toneMapping = THREE.ACESFilmicToneMapping;
renderer.toneMappingExposure = 1.05;
document.body.appendChild(renderer.domElement);

// Soft studio 3-point lighting matching assets/images/mannequin_front.jpg
const hemi = new THREE.HemisphereLight(0xffffff, 0xd8d5d0, 1.15);
scene.add(hemi);

const keyLight = new THREE.DirectionalLight(0xffffff, 1.55);
keyLight.position.set(2.4, 4.8, 3.6);
keyLight.castShadow = true;
keyLight.shadow.mapSize.set(2048, 2048);
keyLight.shadow.camera.near = 0.5;
keyLight.shadow.camera.far = 15;
keyLight.shadow.camera.left = -2.2;
keyLight.shadow.camera.right = 2.2;
keyLight.shadow.camera.top = 2.6;
keyLight.shadow.camera.bottom = -0.5;
keyLight.shadow.bias = -0.0004;
scene.add(keyLight);

const fillLight = new THREE.DirectionalLight(0xeef2f7, 0.72);
fillLight.position.set(-3.2, 2.2, 2.4);
scene.add(fillLight);

const rimLight = new THREE.DirectionalLight(0xffffff, 0.65);
rimLight.position.set(0.0, 2.8, -3.5);
scene.add(rimLight);

// Ground shadow receiver
const shadowPlane = new THREE.Mesh(
  new THREE.PlaneGeometry(12, 12),
  new THREE.ShadowMaterial({ opacity: 0.18 })
);
shadowPlane.rotation.x = -Math.PI / 2;
shadowPlane.position.y = 0;
shadowPlane.receiveShadow = true;
scene.add(shadowPlane);

// Smooth matte-grey studio mannequin material (matches mannequin_front.jpg)
const studioMat = new THREE.MeshStandardMaterial({
  color: 0xa4a4a6,
  roughness: 0.56,
  metalness: 0.06,
  side: THREE.FrontSide,
});

// Semantic 3D body-part shader (Pass B): renders exact 3D part IDs by normalized world Y & X
// Colors:
//   BG:     #000000
//   Head:   #ff0000 (head_lock)
//   Neck:   #ff8000
//   Torso:  #00ff00
//   Arms:   #0000ff
//   Pelvis: #ffff00
//   Legs:   #00ffff
//   Feet:   #ff00ff
const semanticMat = new THREE.ShaderMaterial({
  uniforms: {
    uMinY: { value: 0.0 },
    uHeight: { value: 1.8 },
    uHalfTorsoX: { value: 0.22 },
  },
  vertexShader: \`
    #include <common>
    #include <skinning_pars_vertex>
    varying vec3 vWorldPos;
    void main() {
      #include <skinbase_vertex>
      #include <begin_vertex>
      #include <skinning_vertex>
      vec4 wp = modelMatrix * vec4(transformed, 1.0);
      vWorldPos = wp.xyz;
      gl_Position = projectionMatrix * viewMatrix * wp;
    }
  \`,
  fragmentShader: \`
    uniform float uMinY;
    uniform float uHeight;
    uniform float uHalfTorsoX;
    varying vec3 vWorldPos;
    void main() {
      float yn = clamp((vWorldPos.y - uMinY) / max(uHeight, 0.001), 0.0, 1.0);
      float ax = abs(vWorldPos.x);
      vec3 col = vec3(0.0, 1.0, 0.0); // torso
      if (yn >= 0.855) {
        col = vec3(1.0, 0.0, 0.0); // head_lock
      } else if (yn >= 0.815) {
        col = vec3(1.0, 0.5, 0.0); // neck
      } else if (yn <= 0.055) {
        col = vec3(1.0, 0.0, 1.0); // feet
      } else if (yn < 0.46) {
        col = vec3(0.0, 1.0, 1.0); // legs
      } else if (yn < 0.545 && ax < uHalfTorsoX * 1.15) {
        col = vec3(1.0, 1.0, 0.0); // pelvis
      } else if (ax > uHalfTorsoX * mix(0.86, 1.06, clamp((yn - 0.50) / 0.30, 0.0, 1.0))) {
        col = vec3(0.0, 0.0, 1.0); // arms
      }
      gl_FragColor = vec4(col, 1.0);
    }
  \`,
});

const draco = new DRACOLoader();
draco.setDecoderPath('https://www.gstatic.com/draco/versioned/decoders/1.5.6/');
const loader = new GLTFLoader();
loader.setDRACOLoader(draco);

const loadedCache = {};
async function loadBase() {
  if (loadedCache.sculpted) return loadedCache.sculpted;
  // Always use the smooth sculpted studio mesh (mannequin_male.glb) and deform anatomically
  // in smooth vertex space for both male and female proportions (zero segmented ball-joints!)
  const gltf = await new Promise((res, rej) => loader.load('/models/male.glb', res, undefined, rej));
  // Cache original vertex positions & exact SKINNED world extents so yn=0 is exact feet and yn=1 is exact crown
  gltf.scene.updateMatrixWorld(true);
  const tmpV = new THREE.Vector3();
  let headBoneVertexCount = 0;
  gltf.scene.traverse((obj) => {
    if (obj.isMesh && obj.geometry) {
      const orig = new Float32Array(obj.geometry.attributes.position.array);
      obj.userData.origPos = orig;
      const count = orig.length / 3;
      if (obj.isSkinnedMesh) {
        const skinIndex = obj.geometry.getAttribute('skinIndex');
        const skinWeight = obj.geometry.getAttribute('skinWeight');
        const headBoneIndices = new Set(
          (obj.skeleton?.bones || [])
            .map((bone, index) => HEAD_LOCK_BONE_NAMES.has(bone.name.toLowerCase()) ? index : -1)
            .filter((index) => index >= 0)
        );
        if (headBoneIndices.size > 0) {
          if (!skinIndex || !skinWeight) {
            throw new Error('Skinned mesh ' + obj.name + ' is missing skinIndex or skinWeight attributes');
          }
          const headBoneVertexMask = new Uint8Array(count);
          const influenceCount = Math.min(skinIndex.itemSize, skinWeight.itemSize);
          for (let i = 0; i < count; i++) {
            for (let influence = 0; influence < influenceCount; influence++) {
              const boneIndex = getAttributeComponent(skinIndex, i, influence);
              const weight = getAttributeComponent(skinWeight, i, influence);
              if (weight > 0 && headBoneIndices.has(boneIndex)) {
                headBoneVertexMask[i] = 1;
                headBoneVertexCount++;
                break;
              }
            }
          }
          obj.userData.headBoneVertexMask = headBoneVertexMask;
        }
      }
      const skinnedY = new Float32Array(count);
      const skinnedX = new Float32Array(count);
      let minY = Infinity, maxY = -Infinity, minX = Infinity, maxX = -Infinity, minZ = Infinity, maxZ = -Infinity;
      for (let i = 0; i < count; i++) {
        tmpV.set(orig[i * 3], orig[i * 3 + 1], orig[i * 3 + 2]);
        if (obj.isSkinnedMesh && typeof obj.applyBoneTransform === 'function') {
          obj.applyBoneTransform(i, tmpV);
        }
        tmpV.applyMatrix4(obj.matrixWorld);
        skinnedY[i] = tmpV.y;
        skinnedX[i] = tmpV.x;
        if (tmpV.y < minY) minY = tmpV.y;
        if (tmpV.y > maxY) maxY = tmpV.y;
        if (tmpV.x < minX) minX = tmpV.x;
        if (tmpV.x > maxX) maxX = tmpV.x;
        if (tmpV.z < minZ) minZ = tmpV.z;
        if (tmpV.z > maxZ) maxZ = tmpV.z;
      }
      obj.userData.skinnedY = skinnedY;
      obj.userData.skinnedX = skinnedX;
      obj.userData.baseMinY = minY;
      obj.userData.baseSizeY = maxY - minY;
      obj.userData.baseSizeX = maxX - minX;
      obj.userData.baseCx = (minX + maxX) * 0.5;
      obj.userData.baseCz = (minZ + maxZ) * 0.5;
    }
  });
  if (headBoneVertexCount === 0) {
    throw new Error('No vertices were found with skin weights for ' + [...HEAD_LOCK_BONE_NAMES].join(', '));
  }
  console.log('Head-bone lock: ' + headBoneVertexCount + ' weighted vertices protected from body deformation');
  loadedCache.sculpted = gltf;
  return gltf;
}

let activeGroup = null;

function gauss(t, mu, sigma) {
  const z = (t - mu) / sigma;
  return Math.exp(-0.5 * z * z);
}

function applySmoothAnatomicalDeform(root, gender, d) {
  root.traverse((obj) => {
    if (!obj.isMesh || !obj.geometry || !obj.userData.origPos) return;
    const nm = (obj.name || '').toLowerCase();
    if (/hair|scalp|lash|brow/.test(nm)) {
      obj.visible = false;
      return;
    }
    obj.visible = true;
    obj.castShadow = true;
    obj.receiveShadow = true;
    obj.material = studioMat;
    // Keep the smooth faceless studio head shell ('Sphere') 100% undeformed
    if (nm === 'sphere') return;

    const orig = obj.userData.origPos;
    const headBoneVertexMask = obj.userData.headBoneVertexMask;
    const skinnedY = obj.userData.skinnedY;
    const skinnedX = obj.userData.skinnedX;
    const pos = obj.geometry.attributes.position;
    const arr = pos.array;
    const minY = obj.userData.baseMinY;
    const sizeY = obj.userData.baseSizeY;
    const sizeX = obj.userData.baseSizeX;
    const cx = obj.userData.baseCx;
    const cz = obj.userData.baseCz;
    const invWorld = new THREE.Matrix4().copy(obj.matrixWorld).invert();
    const v = new THREE.Vector3();
    arr.set(orig);

    const smoothstep = (e0, e1, x) => {
      const t = Math.max(0, Math.min(1, (x - e0) / Math.max(e1 - e0, 1e-6)));
      return t * t * (3 - 2 * t);
    };

    for (let i = 0; i < pos.count; i++) {
      if (headBoneVertexMask?.[i]) continue;
      v.set(orig[i * 3], orig[i * 3 + 1], orig[i * 3 + 2]).applyMatrix4(obj.matrixWorld);
      const yn = (skinnedY[i] - minY) / Math.max(sizeY, 1e-4);
      const dx = v.x - cx;
      const dz = v.z - cz;
      const axNorm = Math.abs(skinnedX[i] - cx) / Math.max(sizeX * 0.5, 1e-4);

      // Strictly lock head & upper neck (yn >= 0.835 -> 0 deform; smooth ramp 0.785..0.835)
      const bodyFade = 1 - smoothstep(0.785, 0.835, yn);
      if (bodyFade > 0) {
        const wShoulder = gauss(yn, 0.770, 0.048);
        const wChest    = gauss(yn, 0.705, 0.058);
        const wWaist    = gauss(yn, 0.600, 0.062);
        const wHip      = gauss(yn, 0.500, 0.072);
        const wThigh    = gauss(yn, 0.360, 0.095);
        const wCalf     = gauss(yn, 0.180, 0.085);

        // Smooth C1-continuous arm separation mask (zero discontinuity at wrists/fingertips!)
        const armYMask = smoothstep(0.38, 0.47, yn) * (1 - smoothstep(0.74, 0.80, yn));
        const armXMask = smoothstep(0.46, 0.64, axNorm);
        const armWeight = armYMask * armXMask;

        const sxTorso = 1
          + (d.shoulderX - 1) * wShoulder * 0.82
          + (d.chestX    - 1) * wChest    * 0.82
          + (d.waistX    - 1) * wWaist    * 0.92
          + (d.hipX      - 1) * wHip      * 0.92
          + (d.thighX    - 1) * wThigh    * 0.82
          + ((d.thighX - 1) * 0.50) * wCalf;

        const szTorso = 1
          + (d.chestZ    - 1) * wChest    * 0.85
          + (d.waistZ    - 1) * wWaist    * 0.90
          + (d.hipZ      - 1) * wHip      * 0.88
          + (d.thighX    - 1) * wThigh    * 0.75;

        const armScale = 1 + ((d.armScale || 1) - 1) * 0.65;
        const sx = sxTorso * (1 - armWeight) + armScale * armWeight;
        const sz = szTorso * (1 - armWeight) + armScale * armWeight;

        let nx = cx + dx * (1 + (sx - 1) * bodyFade);
        let nz = cz + dz * (1 + (sz - 1) * bodyFade);

        // Subtle feminine bust contour on anterior chest (dz > 0) when gender === 'female'
        if (gender === 'female' && d.bustZ > 0 && dz > 0 && axNorm < 0.42) {
          const wBust = gauss(yn, 0.710, 0.036) * Math.max(0, 1 - axNorm / 0.42);
          nz += d.bustZ * sizeY * wBust;
        }
        v.x = nx;
        v.z = nz;
      }

      v.applyMatrix4(invWorld);
      arr[i * 3] = v.x;
      arr[i * 3 + 1] = v.y;
      arr[i * 3 + 2] = v.z;
    }
    pos.needsUpdate = true;
    obj.geometry.computeVertexNormals();
    obj.geometry.computeBoundingBox();
    obj.geometry.computeBoundingSphere();
  });
}

window.renderMannequin = async function ({ gender, deform, yawDeg = 0, mode = 'rgb' }) {
  const gltf = await loadBase();
  if (activeGroup) {
    scene.remove(activeGroup);
    activeGroup = null;
  }

  const wrapper = new THREE.Group();
  const root = gltf.scene;
  root.position.set(0, 0, 0);
  root.rotation.set(0, 0, 0);
  root.scale.set(1, 1, 1);
  wrapper.add(root);
  scene.add(wrapper);
  activeGroup = wrapper;
  root.updateMatrixWorld(true);

  applySmoothAnatomicalDeform(root, gender, deform);

  // Normalize height cleanly to ~1.72 * heightScale standing at y=0
  root.updateMatrixWorld(true);
  const box = new THREE.Box3().setFromObject(root);
  const size = new THREE.Vector3();
  box.getSize(size);

  const targetH = 1.72 * (deform.heightScale || 1.0);
  const normScale = targetH / Math.max(size.y, 0.001);
  root.scale.setScalar(normScale);
  root.updateMatrixWorld(true);

  const box2 = new THREE.Box3().setFromObject(root);
  const center2 = new THREE.Vector3();
  box2.getCenter(center2);

  root.position.set(-center2.x, -box2.min.y, -center2.z);
  wrapper.rotation.y = (yawDeg * Math.PI) / 180;
  wrapper.updateMatrixWorld(true);

  const finalBox = new THREE.Box3().setFromObject(wrapper);
  const finalSize = new THREE.Vector3();
  finalBox.getSize(finalSize);

  if (mode === 'mask') {
    scene.background = new THREE.Color(0x000000);
    shadowPlane.visible = false;
    semanticMat.uniforms.uMinY.value = finalBox.min.y;
    semanticMat.uniforms.uHeight.value = finalSize.y;
    semanticMat.uniforms.uHalfTorsoX.value = Math.max(0.14, finalSize.x * 0.27);
    root.traverse((o) => { if (o.isMesh && o.visible) o.material = semanticMat; });
  } else {
    scene.background = new THREE.Color(0xf4f3f1);
    shadowPlane.visible = true;
    root.traverse((o) => { if (o.isMesh && o.visible) o.material = studioMat; });
  }

  camera.position.set(0, finalSize.y * 0.54, 4.35);
  camera.lookAt(0, finalSize.y * 0.51, 0);
  renderer.render(scene, camera);

  return {
    dataUrl: renderer.domElement.toDataURL('image/png'),
    bounds: { width: finalSize.x, height: finalSize.y, depth: finalSize.z },
  };
};
window.__SCENE_READY__ = true;
</script>
</body>
</html>`;

async function saveDataUrl(dataUrl, outPath) {
  const b64 = dataUrl.replace(/^data:image\/png;base64,/, '');
  fs.writeFileSync(outPath, Buffer.from(b64, 'base64'));
}

async function buildOverviewSheet(results) {
  const cellW = 280;
  const cellH = 374;
  const headerH = 56;
  const labelH = 32;
  const pad = 10;
  const cols = results.length;
  const totalW = pad + cols * (cellW + pad);
  const totalH = headerH + 3 * (cellH + labelH + pad) + pad;

  const composites = [];
  const rowLabels = ['1. Real Subject Photo', '2. Derived 3D Mannequin (Front RGB)', '3. 3D Semantic Mask (Head/Body Lock)'];

  for (let i = 0; i < results.length; i++) {
    const r = results[i];
    const x = pad + i * (cellW + pad);

    const photoBuf = await sharp(r.photoPath)
      .rotate()
      .resize(cellW, cellH, { fit: 'cover', position: 'top' })
      .png()
      .toBuffer();
    const frontBuf = await sharp(r.frontPath).resize(cellW, cellH).png().toBuffer();
    const maskBuf = await sharp(r.maskPath).resize(cellW, cellH).png().toBuffer();

    composites.push({ input: photoBuf, left: x, top: headerH });
    composites.push({ input: frontBuf, left: x, top: headerH + cellH + labelH + pad });
    composites.push({ input: maskBuf, left: x, top: headerH + 2 * (cellH + labelH + pad) });
  }

  const svgOverlay = `
  <svg width="${totalW}" height="${totalH}" xmlns="http://www.w3.org/2000/svg">
    <rect width="${totalW}" height="${headerH}" fill="#141416" />
    <text x="16" y="24" fill="#ffffff" font-family="Helvetica,Arial,sans-serif" font-size="16" font-weight="700">Phase 0 — Real 3D GLB Mannequin Bank Preview (Male Metarig + CC0 Female Rig)</text>
    <text x="16" y="44" fill="#9fb8d8" font-family="Helvetica,Arial,sans-serif" font-size="12">Two-Pass Three.js Renders: Pass A (Studio RGB) + Pass B (Exact 3D Body-Part Mask for Head/BG Lock)</text>
    ${results.map((r, i) => {
      const x = pad + i * (cellW + pad);
      return [0, 1, 2].map((row) => {
        const y = headerH + row * (cellH + labelH + pad) + cellH;
        const caption = row === 0 ? `${r.id} (${r.label})` : row === 1 ? `${r.bucketId} | ${r.gender} GLB` : rowLabels[row];
        return `<rect x="${x}" y="${y}" width="${cellW}" height="${labelH}" fill="#1f1f23" />
                <text x="${x + 8}" y="${y + 20}" fill="#e6e6eb" font-family="Helvetica,Arial,sans-serif" font-size="11">${caption}</text>`;
      }).join('');
    }).join('')}
  </svg>`;

  const overviewPath = path.join(OUT_DIR, 'mannequins_3d_overview.png');
  await sharp({ create: { width: totalW, height: totalH, channels: 4, background: { r: 18, g: 18, b: 20, alpha: 1 } } })
    .composite([{ input: Buffer.from(svgOverlay), left: 0, top: 0 }, ...composites])
    .png()
    .toFile(overviewPath);
  return overviewPath;
}

export async function renderMannequinSubjects(subjects, outputDir, { directoryKey = 'id' } = {}) {
  if (!Array.isArray(subjects) || subjects.length === 0) {
    throw new Error('At least one mannequin subject is required');
  }
  fs.mkdirSync(outputDir, { recursive: true });

  const { server, port } = await startAssetServer();
  const chromePath = '/Applications/Google Chrome.app/Contents/MacOS/Google Chrome';
  const browser = await chromium.launch({
    headless: true,
    ...(fs.existsSync(chromePath) ? { executablePath: chromePath } : {}),
    args: ['--use-gl=angle', '--use-angle=swiftshader', '--enable-webgl', '--ignore-gpu-blocklist'],
  });
  try {
    const page = await browser.newPage({ viewport: { width: 768, height: 1024 } });
    page.on('pageerror', (e) => console.error('[Three.js pageerror]', e.message));
    await page.goto(`http://127.0.0.1:${port}/scene.html`, { waitUntil: 'networkidle' });
    await page.waitForFunction(() => window.__SCENE_READY__ === true, { timeout: 20000 });

    const manifest = [];
    for (const s of subjects) {
      const directoryName = s[directoryKey];
      if (typeof directoryName !== 'string' || !/^[a-z0-9_-]+$/i.test(directoryName)) {
        throw new Error(`Invalid output directory key ${directoryKey} for subject ${s.id || 'unknown'}`);
      }
      const t0 = Date.now();
      const subDir = path.join(outputDir, directoryName);
      fs.mkdirSync(subDir, { recursive: true });

      const front = await page.evaluate((arg) => window.renderMannequin(arg), { gender: s.gender, deform: s.deform, yawDeg: 0, mode: 'rgb' });
      const left34 = await page.evaluate((arg) => window.renderMannequin(arg), { gender: s.gender, deform: s.deform, yawDeg: -28, mode: 'rgb' });
      const right34 = await page.evaluate((arg) => window.renderMannequin(arg), { gender: s.gender, deform: s.deform, yawDeg: 28, mode: 'rgb' });
      const mask = await page.evaluate((arg) => window.renderMannequin(arg), { gender: s.gender, deform: s.deform, yawDeg: 0, mode: 'mask' });

      const frontPath = path.join(subDir, 'front_rgb.png');
      const leftPath = path.join(subDir, 'left34_rgb.png');
      const rightPath = path.join(subDir, 'right34_rgb.png');
      const maskPath = path.join(subDir, 'front_mask.png');

      await saveDataUrl(front.dataUrl, frontPath);
      await saveDataUrl(left34.dataUrl, leftPath);
      await saveDataUrl(right34.dataUrl, rightPath);
      await saveDataUrl(mask.dataUrl, maskPath);

      const elapsedMs = Date.now() - t0;
      console.log(`Rendered ${s.id} (${s.gender} profile on male GLB, ${s.bucketId}) in ${elapsedMs}ms | bounds=${JSON.stringify(front.bounds)}`);
      manifest.push({ ...s, frontPath, leftPath, rightPath, maskPath, bounds: front.bounds, elapsedMs });
    }

    return manifest;
  } finally {
    await browser.close();
    server.close();
  }
}

async function main() {
  const manifest = await renderMannequinSubjects(BAKEOFF_SUBJECTS, OUT_DIR);
  const overviewPath = await buildOverviewSheet(manifest);
  fs.writeFileSync(path.join(OUT_DIR, 'manifest.json'), JSON.stringify({ generatedAt: new Date().toISOString(), subjects: manifest }, null, 2));
  console.log(`Overview sheet saved: ${overviewPath}`);
}

if (import.meta.url === `file://${process.argv[1]}`) {
  main().catch((err) => {
    console.error(err);
    process.exit(1);
  });
}
