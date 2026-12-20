import * as THREE from 'three';
import { OrbitControls } from 'three/addons/controls/OrbitControls.js';

const palette = [0x1f77b4, 0xff7f0e, 0x2ca02c, 0xd62728, 0x9467bd,
                 0x8c564b, 0xe377c2, 0x7f7f7f, 0xbcbd22, 0x17becf];

function colorOf(id) {
  if (id == null || id === 0) return 0xb0b0b0;
  if (id <= palette.length) return palette[id - 1];
  return new THREE.Color().setHSL(((id - 1 - palette.length) * 0.618034) % 1, 0.55, 0.5).getHex();
}

function shapeGeometry(entity) {
  switch (entity.kind) {
    case 'sphere': return new THREE.SphereGeometry(1, 24, 16);
    case 'box': return new THREE.BoxGeometry(1, 1, 1);
    case 'circle': return new THREE.CircleGeometry(1, 48);
    case 'ellipse': return new THREE.CircleGeometry(1, 48);
    case 'rectangle': return new THREE.PlaneGeometry(1, 1);
    case 'mesh': {
      const positions = [];
      for (const point of entity.vertices) positions.push(...point);
      const indices = [];
      for (const triangle of entity.triangles) indices.push(...triangle);
      const geometry = new THREE.BufferGeometry();
      geometry.setAttribute('position', new THREE.Float32BufferAttribute(positions, 3));
      geometry.setIndex(indices);
      geometry.computeVertexNormals();
      return geometry;
    }
    default: throw new Error(`Unknown geometry kind: ${entity.kind}`);
  }
}

/** One scene controller for the Workbench viewport and rvegen's offline page. */
export function createViewer(container, model, { onSelect = () => {} } = {}) {
  if (model.format !== 'rvegen-geometry-model' || model.version !== 1 || !Array.isArray(model.entities))
    throw new Error('Unsupported rvegen geometry model.');
  const [lx, ly, lz] = model.domain;
  const scene = new THREE.Scene();
  scene.background = new THREE.Color(0xf4f6f8);
  const renderer = new THREE.WebGLRenderer({ antialias: true });
  renderer.setPixelRatio(Math.min(window.devicePixelRatio || 1, 2));
  container.appendChild(renderer.domElement);
  const camera = new THREE.PerspectiveCamera(45, 1, 0.001, 1);
  const center = new THREE.Vector3(lx / 2, ly / 2, lz / 2);
  const radius = Math.max(0.001, Math.hypot(lx, ly, lz) / 2);
  const distance = radius * 2.8;
  camera.near = Math.max(distance / 1000, 0.000001);
  camera.far = distance * 100;
  camera.position.copy(center).add(new THREE.Vector3(distance, distance * 0.8, distance));
  camera.updateProjectionMatrix();
  const controls = new OrbitControls(camera, renderer.domElement);
  controls.target.copy(center);
  controls.update();
  scene.add(new THREE.AmbientLight(0xffffff, 0.6));
  const key = new THREE.DirectionalLight(0xffffff, 0.9);
  key.position.set(lx * 2, ly * 2, lz * 2);
  scene.add(key);
  const box = new THREE.LineSegments(
    new THREE.EdgesGeometry(new THREE.BoxGeometry(lx, ly, Math.max(lz, 0.000001))),
    new THREE.LineBasicMaterial({ color: 0x555555 }));
  box.position.copy(center);
  scene.add(box);

  const objects = new Map();
  const pickables = [];
  const raycaster = new THREE.Raycaster();
  const pointer = new THREE.Vector2();
  const entityById = new Map(model.entities.map((entity) => [entity.id, entity]));
  let selected = null;
  const kinds = ['sphere', 'box', 'circle', 'ellipse', 'rectangle'];
  for (const kind of kinds) {
    const members = model.entities.filter((entity) => entity.kind === kind);
    if (!members.length) continue;
    const geometry = shapeGeometry(members[0]);
    const material = new THREE.MeshStandardMaterial({ color: 0xffffff,
      side: THREE.DoubleSide, roughness: 0.55 });
    const mesh = new THREE.InstancedMesh(geometry, material, members.length);
    mesh.userData.ids = members.map((entity) => entity.id);
    members.forEach((entity, index) => {
      const position = new THREE.Vector3(...entity.center);
      const rotation = new THREE.Quaternion();
      const scale = new THREE.Vector3(1, 1, 1);
      if (kind === 'sphere' || kind === 'circle') scale.setScalar(entity.radius);
      if (kind === 'box') scale.set(...entity.size);
      if (kind === 'rectangle') scale.set(entity.size[0], entity.size[1], 1);
      if (kind === 'ellipse') {
        scale.set(entity.radii[0], entity.radii[1], 1);
        rotation.setFromAxisAngle(new THREE.Vector3(0, 0, 1), entity.angle);
      }
      const matrix = new THREE.Matrix4().compose(position, rotation, scale);
      mesh.setMatrixAt(index, matrix);
      mesh.setColorAt(index, new THREE.Color(colorOf(entity.phase_id)));
      objects.set(entity.id, { mesh, index, matrix, color: colorOf(entity.phase_id) });
    });
    mesh.instanceMatrix.needsUpdate = true;
    if (mesh.instanceColor) mesh.instanceColor.needsUpdate = true;
    scene.add(mesh);
    pickables.push(mesh);
  }
  for (const entity of model.entities.filter((item) => item.kind === 'mesh')) {
    const geometry = shapeGeometry(entity);
    const material = new THREE.MeshStandardMaterial({ color: colorOf(entity.phase_id),
      side: THREE.DoubleSide, roughness: 0.55 });
    const mesh = new THREE.Mesh(geometry, material);
    mesh.userData.entityId = entity.id;
    scene.add(mesh);
    objects.set(entity.id, { mesh, index: null, color: colorOf(entity.phase_id) });
    pickables.push(mesh);
  }

  function resize() {
    const width = Math.max(1, container.clientWidth);
    const height = Math.max(1, container.clientHeight);
    camera.aspect = width / height;
    camera.updateProjectionMatrix();
    renderer.setSize(width, height);
  }
  const observer = new ResizeObserver(resize);
  observer.observe(container);
  resize();
  let frame = 0;
  function draw() {
    frame = requestAnimationFrame(draw);
    controls.update();
    renderer.render(scene, camera);
  }
  draw();

  function click(event) {
    const bounds = renderer.domElement.getBoundingClientRect();
    pointer.set((event.clientX - bounds.left) / bounds.width * 2 - 1,
                -(event.clientY - bounds.top) / bounds.height * 2 + 1);
    raycaster.setFromCamera(pointer, camera);
    const hit = raycaster.intersectObjects(pickables, false)[0];
    if (hit) onSelect(hit.instanceId === undefined
      ? hit.object.userData.entityId : hit.object.userData.ids[hit.instanceId]);
  }
  renderer.domElement.addEventListener('click', click);

  function setVisible(id, visible) {
    const handle = objects.get(id);
    if (!handle) return;
    if (handle.index === null) handle.mesh.visible = visible;
    else {
      handle.mesh.setMatrixAt(handle.index, visible ? handle.matrix : new THREE.Matrix4().makeScale(0, 0, 0));
      handle.mesh.instanceMatrix.needsUpdate = true;
    }
  }

  return {
    setVisible,
    setPhaseVisible(phaseId, visible) {
      for (const entity of entityById.values())
        if (entity.phase_id === phaseId) setVisible(entity.id, visible);
    },
    setSelected(id) {
      if (selected !== null && objects.has(selected)) {
        const old = objects.get(selected);
        if (old.index === null) old.mesh.material.emissive.setHex(0x000000);
        else old.mesh.setColorAt(old.index, new THREE.Color(old.color));
      }
      selected = id;
      if (id !== null && objects.has(id)) {
        const next = objects.get(id);
        if (next.index === null) next.mesh.material.emissive.setHex(0x666600);
        else next.mesh.setColorAt(next.index, new THREE.Color(0xffff00));
      }
      for (const mesh of pickables)
        if (mesh.instanceColor) mesh.instanceColor.needsUpdate = true;
    },
    dispose() {
      cancelAnimationFrame(frame);
      observer.disconnect();
      renderer.domElement.removeEventListener('click', click);
      controls.dispose();
      for (const object of pickables) {
        object.geometry.dispose();
        object.material.dispose();
      }
      box.geometry.dispose();
      box.material.dispose();
      renderer.dispose();
      renderer.domElement.remove();
    },
  };
}
