/**
 * hero.js - Three.js WebGL Ambient Ribbon & Particle Field
 * Confined cleanly inside the obsidian molecular viewport frame.
 */

let heroScene, heroCamera, heroRenderer, heroAnimId = 0;
let heroObserver = null;
let isHeroInView = true;
let ribbonMesh, abRibbonMesh, instancedSpheres, particles;
let mouseX = 0, mouseY = 0, targetX = 0, targetY = 0;

export function initHeroCanvas() {
  const container = document.getElementById('hero-canvas');
  if (!container || typeof THREE === 'undefined') return;

  if (window.matchMedia('(prefers-reduced-motion: reduce)').matches) {
    return;
  }

  if (heroRenderer) {
    destroyHeroCanvas();
  }

  const initW = Math.max(container.clientWidth, 320);
  const initH = Math.max(container.clientHeight, 320);

  heroScene = new THREE.Scene();
  heroCamera = new THREE.PerspectiveCamera(45, initW / initH, 0.1, 1000);
  heroCamera.position.z = 64;

  try {
    heroRenderer = new THREE.WebGLRenderer({ alpha: true, antialias: true, powerPreference: 'high-performance' });
    heroRenderer.setSize(initW, initH);
    heroRenderer.setPixelRatio(Math.min(window.devicePixelRatio, 2));
    container.appendChild(heroRenderer.domElement);
  } catch (e) {
    console.warn('WebGL init failed for hero canvas:', e);
    return;
  }

  // Antigen-like helical tube (Cerulean)
  const points = [];
  const numPoints = 80;
  for (let i = 0; i < numPoints; i++) {
    const t = (i / numPoints) * Math.PI * 6;
    const x = Math.sin(t) * 15 + Math.cos(t * 0.4) * 7;
    const y = (i - numPoints / 2) * 0.72;
    const z = Math.cos(t) * 15 + Math.sin(t * 0.4) * 7;
    points.push(new THREE.Vector3(x, y, z));
  }

  const curve = new THREE.CatmullRomCurve3(points);
  const tubeGeometry = new THREE.TubeGeometry(curve, 100, 0.44, 8, false);
  const tubeMaterial = new THREE.MeshStandardMaterial({
    color: 0x0284c7,
    emissive: 0x075985,
    roughness: 0.3,
    metalness: 0.75,
    transparent: true,
    opacity: 0.9,
  });
  ribbonMesh = new THREE.Mesh(tubeGeometry, tubeMaterial);
  heroScene.add(ribbonMesh);

  // Antibody Fv-like loop (Royal Indigo)
  const abPoints = [];
  for (let i = 0; i < 60; i++) {
    const t = (i / 60) * Math.PI * 4;
    const x = Math.cos(t) * 11 + 8;
    const y = (i - 30) * 0.65 - 4;
    const z = Math.sin(t) * 11;
    abPoints.push(new THREE.Vector3(x, y, z));
  }
  const abCurve = new THREE.CatmullRomCurve3(abPoints);
  const abTubeGeometry = new THREE.TubeGeometry(abCurve, 80, 0.4, 8, false);
  const abTubeMaterial = new THREE.MeshStandardMaterial({
    color: 0x4f46e5,
    emissive: 0x1e1b4b,
    roughness: 0.3,
    metalness: 0.75,
    transparent: true,
    opacity: 0.85,
  });
  abRibbonMesh = new THREE.Mesh(abTubeGeometry, abTubeMaterial);
  heroScene.add(abRibbonMesh);

  // Alpha-carbon backbone nodes
  const atomCount = 85;
  const sphereGeometry = new THREE.SphereGeometry(0.65, 16, 16);
  const sphereMaterial = new THREE.MeshStandardMaterial({
    color: 0x38bdf8,
    emissive: 0x0369a1,
    roughness: 0.25,
    metalness: 0.85,
  });
  instancedSpheres = new THREE.InstancedMesh(sphereGeometry, sphereMaterial, atomCount);

  const dummy = new THREE.Object3D();
  const curvePoints = curve.getPoints(atomCount);
  for (let i = 0; i < atomCount; i++) {
    dummy.position.copy(curvePoints[i]);
    const scale = 0.6 + Math.sin(i * 0.5) * 0.28;
    dummy.scale.set(scale, scale, scale);
    dummy.updateMatrix();
    instancedSpheres.setMatrixAt(i, dummy.matrix);
  }
  heroScene.add(instancedSpheres);

  // Subtle 5.0 Å contact interaction envelope particles
  const particleCount = 110;
  const particleGeometry = new THREE.BufferGeometry();
  const particlePositions = new Float32Array(particleCount * 3);
  for (let i = 0; i < particleCount * 3; i += 3) {
    particlePositions[i] = (Math.random() - 0.5) * 48;
    particlePositions[i + 1] = (Math.random() - 0.5) * 40;
    particlePositions[i + 2] = (Math.random() - 0.5) * 40;
  }
  particleGeometry.setAttribute('position', new THREE.BufferAttribute(particlePositions, 3));
  const particleMaterial = new THREE.PointsMaterial({
    color: 0x10b981,
    size: 1.0,
    transparent: true,
    opacity: 0.55,
    blending: THREE.AdditiveBlending,
  });
  particles = new THREE.Points(particleGeometry, particleMaterial);
  heroScene.add(particles);

  const ambientLight = new THREE.AmbientLight(0xffffff, 0.78);
  heroScene.add(ambientLight);

  const ceruleanLight = new THREE.PointLight(0x38bdf8, 2.8, 100);
  ceruleanLight.position.set(24, 20, 24);
  heroScene.add(ceruleanLight);

  const indigoLight = new THREE.PointLight(0x6366f1, 2.8, 100);
  indigoLight.position.set(-24, -18, -24);
  heroScene.add(indigoLight);

  window.addEventListener('mousemove', onMouseMove, { passive: true });
  window.addEventListener('resize', onResize);
  document.addEventListener('visibilitychange', onVisibilityChange);

  if (typeof IntersectionObserver !== 'undefined') {
    heroObserver = new IntersectionObserver(
      (entries) => {
        const entry = entries[0];
        isHeroInView = Boolean(entry && entry.isIntersecting);
        syncAnimationLoop();
      },
      { threshold: 0.01 }
    );
    heroObserver.observe(container);
  }

  syncAnimationLoop();
}

function onVisibilityChange() {
  syncAnimationLoop();
}

function syncAnimationLoop() {
  const shouldRun = isHeroInView && !document.hidden;
  if (shouldRun && !heroAnimId) {
    animate();
  } else if (!shouldRun && heroAnimId) {
    cancelAnimationFrame(heroAnimId);
    heroAnimId = 0;
  }
}

function onMouseMove(e) {
  const windowHalfX = window.innerWidth / 2;
  const windowHalfY = window.innerHeight / 2;
  targetX = (e.clientX - windowHalfX) * 0.0005;
  targetY = (e.clientY - windowHalfY) * 0.0005;
}

function onResize() {
  const container = document.getElementById('hero-canvas');
  if (!container || !heroRenderer || !heroCamera) return;
  const w = container.clientWidth;
  const h = container.clientHeight;
  if (w <= 0 || h <= 0) return;
  heroCamera.aspect = w / h;
  heroCamera.updateProjectionMatrix();
  heroRenderer.setSize(w, h);
}

function animate() {
  if (!isHeroInView || document.hidden) {
    heroAnimId = 0;
    return;
  }
  heroAnimId = requestAnimationFrame(animate);

  const container = document.getElementById('hero-canvas');
  if (!container || container.clientWidth <= 0 || container.clientHeight <= 0) {
    return;
  }

  mouseX += (targetX - mouseX) * 0.05;
  mouseY += (targetY - mouseY) * 0.05;

  if (ribbonMesh) {
    ribbonMesh.rotation.y += 0.0025;
    ribbonMesh.rotation.x = Math.sin(Date.now() * 0.0005) * 0.18 + mouseY * 1.8;
    ribbonMesh.rotation.z = mouseX * 1.8;
  }
  if (abRibbonMesh) {
    abRibbonMesh.rotation.y -= 0.002;
    abRibbonMesh.rotation.z = Math.cos(Date.now() * 0.0006) * 0.14;
  }
  if (instancedSpheres && ribbonMesh) {
    instancedSpheres.rotation.y += 0.0025;
    instancedSpheres.rotation.x = ribbonMesh.rotation.x;
    instancedSpheres.rotation.z = ribbonMesh.rotation.z;
  }
  if (particles) {
    particles.rotation.y -= 0.0009;
    particles.rotation.x += 0.0006;
  }

  if (heroRenderer && heroScene && heroCamera) {
    try {
      heroRenderer.render(heroScene, heroCamera);
    } catch {}
  }
}

export function destroyHeroCanvas() {
  if (heroAnimId) {
    cancelAnimationFrame(heroAnimId);
    heroAnimId = 0;
  }
  if (heroObserver) {
    heroObserver.disconnect();
    heroObserver = null;
  }
  window.removeEventListener('mousemove', onMouseMove);
  window.removeEventListener('resize', onResize);
  document.removeEventListener('visibilitychange', onVisibilityChange);
  if (heroRenderer) {
    heroRenderer.dispose();
    if (heroRenderer.domElement && heroRenderer.domElement.parentNode) {
      heroRenderer.domElement.parentNode.removeChild(heroRenderer.domElement);
    }
    heroRenderer = null;
  }
}
