import * as THREE from 'three';
import { OrbitControls } from 'three/addons/OrbitControls.js';

export class FishViewer {
  constructor(containerId) {
    this.container = document.getElementById(containerId);
    this.scores = null;
    this.thresholdHigh = 70;
    this.thresholdLow = 40;

    this._initScene();
    this._initLights();
    this._buildFish();
    this._initControls();
    this._initRaycaster();
    this._animate();

    window.addEventListener('resize', () => this._onResize());
  }

  _initScene() {
    const w = this.container.clientWidth || 400;
    const h = this.container.clientHeight || 350;
    this.scene = new THREE.Scene();
    this.camera = new THREE.PerspectiveCamera(30, w / h, 0.1, 20);
    this.camera.position.set(0, 1.5, 4);
    this.renderer = new THREE.WebGLRenderer({ antialias: true, alpha: true });
    this.renderer.setSize(w, h);
    this.renderer.setPixelRatio(Math.min(window.devicePixelRatio, 2));
    this.renderer.setClearColor(0x000000, 0);
    this.renderer.shadowMap.enabled = true;
    this.container.appendChild(this.renderer.domElement);
  }

  _initLights() {
    const ambient = new THREE.AmbientLight(0xffffff, 0.5);
    this.scene.add(ambient);
    const dir = new THREE.DirectionalLight(0xffffff, 1.2);
    dir.position.set(2, 5, 3);
    dir.castShadow = true;
    this.scene.add(dir);
    const back = new THREE.DirectionalLight(0x88aaff, 0.4);
    back.position.set(-2, -1, -3);
    this.scene.add(back);
  }

  _makeMat(color, opacity = 0.85) {
    return new THREE.MeshPhysicalMaterial({
      color,
      transparent: true,
      opacity,
      roughness: 0.3,
      metalness: 0.1,
      clearcoat: 0.2,
      side: THREE.DoubleSide,
    });
  }

  _buildFish() {
    this.fish = new THREE.Group();
    this.parts = {};

    // Body (ellipsoid)
    const bodyGeo = new THREE.IcosahedronGeometry(0.9, 2);
    const bodyMat = this._makeMat(0x8899aa);
    const body = new THREE.Mesh(bodyGeo, bodyMat);
    body.scale.set(1.8, 0.9, 0.6);
    body.position.set(0, 0, 0);
    body.userData.partName = 'body';
    this.fish.add(body);
    this.parts.body = body;

    // Head
    const headGeo = new THREE.SphereGeometry(0.55, 16, 12);
    const headMat = this._makeMat(0x8899aa);
    const head = new THREE.Mesh(headGeo, headMat);
    head.position.set(1.3, 0.05, 0);
    head.scale.set(1.0, 0.85, 0.8);
    head.userData.partName = 'head';
    this.fish.add(head);
    this.parts.head = head;

    // Tail fork (two cones)
    for (let side = -1; side <= 1; side += 2) {
      const tailGeo = new THREE.ConeGeometry(0.4, 0.6, 6);
      const tailMat = this._makeMat(0x8899aa);
      const tail = new THREE.Mesh(tailGeo, tailMat);
      tail.position.set(-1.65, -0.05, side * 0.4);
      tail.rotation.z = side * 0.4;
      tail.rotation.x = 0.1;
      tail.userData.partName = 'tail';
      this.fish.add(tail);
      if (side === -1) this.parts.tail = tail;
    }

    // Belly
    const bellyGeo = new THREE.SphereGeometry(0.7, 12, 10, 0, Math.PI * 2, 0, Math.PI / 2);
    const bellyMat = this._makeMat(0x8899aa);
    const belly = new THREE.Mesh(bellyGeo, bellyMat);
    belly.position.set(-0.2, -0.55, 0);
    belly.scale.set(1.4, 0.6, 0.9);
    belly.userData.partName = 'belly';
    this.fish.add(belly);
    this.parts.belly = belly;

    // Dorsal fin
    const dorsalGeo = new THREE.ConeGeometry(0.25, 0.45, 6);
    const dorsalMat = this._makeMat(0x8899aa);
    const dorsal = new THREE.Mesh(dorsalGeo, dorsalMat);
    dorsal.position.set(-0.15, 0.9, 0);
    dorsal.rotation.x = -0.1;
    dorsal.userData.partName = 'dorsal_fin';
    this.fish.add(dorsal);
    this.parts.dorsal_fin = dorsal;

    // Pectoral fins
    for (let side = -1; side <= 1; side += 2) {
      const finGeo = new THREE.ConeGeometry(0.18, 0.35, 4);
      const finMat = this._makeMat(0x8899aa);
      const fin = new THREE.Mesh(finGeo, finMat);
      fin.position.set(0.5, -0.15, side * 0.6);
      fin.rotation.z = side * 0.6;
      fin.rotation.x = -0.3;
      fin.userData.partName = 'pectoral_fins';
      this.fish.add(fin);
      if (side === -1) this.parts.pectoral_fins = fin;
    }

    this.scene.add(this.fish);
  }

  _initControls() {
    this.controls = new OrbitControls(this.camera, this.renderer.domElement);
    this.controls.enableDamping = true;
    this.controls.dampingFactor = 0.08;
    this.controls.minDistance = 1.5;
    this.controls.maxDistance = 8;
    this.controls.target.set(0, 0, 0);
  }

  _initRaycaster() {
    this.raycaster = new THREE.Raycaster();
    this.pointer = new THREE.Vector2();
    this.hoveredPart = null;

    const canvas = this.renderer.domElement;
    canvas.addEventListener('pointermove', (e) => {
      const rect = canvas.getBoundingClientRect();
      this.pointer.x = ((e.clientX - rect.left) / rect.width) * 2 - 1;
      this.pointer.y = -((e.clientY - rect.top) / rect.height) * 2 + 1;
    });
    canvas.addEventListener('pointerleave', () => {
      this.pointer.x = -999;
      this._hideTooltip();
    });
  }

  _animate() {
    requestAnimationFrame(() => this._animate());
    this.controls.update();
    this._checkHover();
    this.renderer.render(this.scene, this.camera);
  }

  _checkHover() {
    this.raycaster.setFromCamera(this.pointer, this.camera);
    const meshes = Object.values(this.parts);
    const intersects = this.raycaster.intersectObjects(meshes);
    if (intersects.length > 0) {
      const hit = intersects[0].object;
      const partName = hit.userData.partName;
      this._showTooltip(partName, intersects[0].point);
    } else {
      this._hideTooltip();
    }
  }

  _showTooltip(partName, point) {
    const el = document.getElementById('fishTooltip');
    if (!el) return;
    const part = this.scores?.parts?.[partName];
    if (!part) { el.style.display = 'none'; return; }
    el.innerHTML = `<strong>${part.label}</strong><br>Score: ${part.score}/100<br>Value: ${part.raw_value} ${part.unit}`;
    el.style.display = 'block';

    const canvas = this.renderer.domElement;
    const rect = canvas.getBoundingClientRect();
    const pos = point.clone().project(this.camera);
    const x = (pos.x * 0.5 + 0.5) * rect.width + rect.left;
    const y = (-pos.y * 0.5 + 0.5) * rect.height + rect.top;
    el.style.left = Math.min(x + 10, window.innerWidth - 180) + 'px';
    el.style.top = Math.max(y - 10, 0) + 'px';
  }

  _hideTooltip() {
    const el = document.getElementById('fishTooltip');
    if (el) el.style.display = 'none';
  }

  update(scores) {
    this.scores = scores;
    if (!scores?.parts) return;
    for (const [partName, data] of Object.entries(scores.parts)) {
      const mesh = this.parts[partName];
      if (!mesh) continue;
      const color = this._scoreToColor(data.score);
      mesh.material.color.setHex(color);
    }
  }

  _scoreToColor(score) {
    if (score >= this.thresholdHigh) return 0x00cc66;
    if (score >= this.thresholdLow) return 0xffcc00;
    return 0xcc3300;
  }

  setThresholds(low, high) {
    this.thresholdLow = low;
    this.thresholdHigh = high;
    if (this.scores) this.update(this.scores);
  }

  resetColors() {
    for (const mesh of Object.values(this.parts)) {
      mesh.material.color.setHex(0x8899aa);
    }
    this.scores = null;
  }

  _onResize() {
    const w = this.container.clientWidth;
    const h = this.container.clientHeight;
    this.camera.aspect = w / h;
    this.camera.updateProjectionMatrix();
    this.renderer.setSize(w, h);
  }

  dispose() {
    this.renderer.dispose();
    this.container.removeChild(this.renderer.domElement);
  }
}
