/* YOLO Studio - Auto-Training Pipeline Application JS */

let currentTab = 'dashboard';
let statusData = null;
let currentReviewItems = [];
let selectedReviewItem = null;
let currentShapes = [];
let mapChart = null;

/**
 * Safely parse a fetch Response as JSON.
 * Throws a friendly error when the server returns HTML instead of JSON
 * (e.g. when the static mount catches an unmatched route).
 */
async function safeJson(res) {
  const ct = res.headers.get('content-type') || '';
  if (!ct.includes('application/json')) {
    const text = await res.text();
    throw new Error(`Server trả về dữ liệu không phải JSON (HTTP ${res.status}). Kiểm tra lại server.`);
  }
  return res.json();
}

document.addEventListener('DOMContentLoaded', () => {
  initTabs();
  initDropzone();
  initEvents();
  fetchPipelineStatus();
  fetchConfigs();
  fetchHistory();

  // Poll status and logs every 2.5 seconds
  setInterval(fetchPipelineStatus, 2500);
  setInterval(fetchLogs, 2500);
});

// Tab Switcher
function initTabs() {
  const navItems = document.querySelectorAll('.nav-item');
  navItems.forEach(item => {
    item.addEventListener('click', () => {
      const targetTab = item.getAttribute('data-tab');
      switchTab(targetTab);
    });
  });
}

function switchTab(tabId) {
  currentTab = tabId;
  document.querySelectorAll('.nav-item').forEach(el => el.classList.remove('active'));
  document.querySelectorAll('.tab-content').forEach(el => el.classList.remove('active'));

  const navBtn = document.querySelector(`.nav-item[data-tab="${tabId}"]`);
  const tabSection = document.getElementById(`tab-${tabId}`);

  if (navBtn) navBtn.classList.add('active');
  if (tabSection) tabSection.classList.add('active');

  // Update Page Title
  const titles = {
    dashboard: ['Pipeline Control Center', 'Quản lý toàn bộ quy trình tự động huấn luyện YOLO từ thu thập dữ liệu đến đánh giá mô hình'],
    review: ['Human Review Queue (Kiểm Duyệt Độ Tin Cậy Thấp)', 'Kiểm tra, chỉnh sửa khung nhãn và phê duyệt dữ liệu chuyển sang bucket reviewed/'],
    config: ['Cấu Hình & Tham Số Hệ Thống', 'Tùy chỉnh thông số trong params.yaml, configs/autolabel.yaml và configs/training.yaml'],
    evaluation: ['Cổng Kiểm Duyệt mAP (Regression Gate)', 'Đánh giá chất lượng mô hình mới so với sản xuất trên tập Fixed Holdout Test Set'],
    history: ['Lịch Sử Phiên Bản Mô Hình', 'Quản lý các tag DVC/Git và thao tác Rollback mô hình sản xuất']
  };

  if (titles[tabId]) {
    document.getElementById('page-title').innerText = titles[tabId][0];
    document.getElementById('page-subtitle').innerText = titles[tabId][1];
  }

  if (tabId === 'review') loadReviewQueue();
  if (tabId === 'evaluation') updateEvalTab();
  if (tabId === 'history') fetchHistory();
}

// Fetch Pipeline Status
async function fetchPipelineStatus() {
  try {
    const res = await fetch('/api/status');
    statusData = await safeJson(res);

    // Update stats
    document.getElementById('stat-incoming-count').innerText = statusData.counts.incoming;
    document.getElementById('stat-needs-review-count').innerText = statusData.counts.needs_review;
    document.getElementById('stat-auto-accepted-count').innerText = statusData.counts.auto_accepted;
    document.getElementById('stat-holdout-count').innerText = statusData.counts.holdout_images;
    document.getElementById('review-badge-count').innerText = statusData.counts.needs_review;

    // Sidebar status
    document.getElementById('current-model-tag').innerText = statusData.versions.current_model || 'N/A';
    document.getElementById('next-model-tag').innerText = statusData.versions.new;

    const sysDot = document.getElementById('sys-status-dot');
    const sysText = document.getElementById('sys-status-text');

    if (statusData.is_running) {
      sysDot.className = 'status-dot yellow';
      sysText.innerText = `Running: ${statusData.current_step}`;
    } else {
      sysDot.className = 'status-dot green';
      sysText.innerText = 'Ready';
    }

    updateClassSelector(statusData.classes || []);
  } catch (err) {
    console.error('Error fetching pipeline status:', err);
  }
}

// Fetch Configurations
async function fetchConfigs() {
  try {
    const res = await fetch('/api/configs');
    const data = await safeJson(res);

    if (data.params && data.params.versions) {
      document.getElementById('cfg-prev-ver').value = data.params.versions.prev || '';
      document.getElementById('cfg-new-ver').value = data.params.versions.new || '';
    }

    if (data.autolabel) {
      document.getElementById('cfg-conf-high').value = data.autolabel.CONF_HIGH || 0.6;
      document.getElementById('cfg-conf-low').value = data.autolabel.CONF_LOW || 0.25;
      document.getElementById('cfg-autolabel-imgsz').value = data.autolabel.imgsz || 640;
      document.getElementById('cfg-autolabel-device').value = data.autolabel.device ?? '0';
      document.getElementById('cfg-autolabel-iou').value = data.autolabel.iou ?? 0.5;
      document.getElementById('cfg-autolabel-max-det').value = data.autolabel.max_det ?? 300;
      document.getElementById('cfg-autolabel-pretrained-fallback').value = data.autolabel.pretrained_fallback || 'models/yolo11n.pt';
      document.getElementById('cfg-classes-list').value = (data.autolabel.classes || []).join('\n');
    }

    if (data.training) {
      const train = data.training.training || {};
      const evalCfg = data.training.evaluation || {};
      document.getElementById('cfg-train-epochs').value = train.epochs || 50;
      document.getElementById('cfg-train-imgsz').value = train.imgsz || 640;
      document.getElementById('cfg-train-batch').value = train.batch || 16;
      document.getElementById('cfg-train-lr0').value = train.lr0 || 0.001;
      document.getElementById('cfg-train-lrf').value = train.lrf || 0.01;
      document.getElementById('cfg-train-patience').value = train.patience || 10;
      document.getElementById('cfg-train-workers').value = train.workers || 8;
      document.getElementById('cfg-train-device').value = train.device ?? '0';
      document.getElementById('cfg-train-seed').value = train.seed ?? 42;
      document.getElementById('cfg-train-pretrained-fallback').value = train.pretrained_fallback || 'models/yolo11n.pt';
      document.getElementById('cfg-train-optimizer').value = train.optimizer || 'AdamW';
      document.getElementById('cfg-eval-threshold').value = evalCfg.threshold || 0.01;
      document.getElementById('cfg-eval-imgsz').value = evalCfg.imgsz || 640;
      document.getElementById('cfg-eval-device').value = evalCfg.device ?? '0';
      document.getElementById('cfg-eval-holdout-data-yaml').value = evalCfg.holdout_data_yaml || 'data/datasets/holdout_test/data.yaml';
    }
  } catch (err) {
    console.error('Error fetching configs:', err);
  }
}

async function saveAutolabelConfig() {
  const prev = document.getElementById('cfg-prev-ver').value.trim();
  const newVer = document.getElementById('cfg-new-ver').value.trim();
  const confHigh = parseFloat(document.getElementById('cfg-conf-high').value);
  const confLow = parseFloat(document.getElementById('cfg-conf-low').value);
  const imgsz = parseInt(document.getElementById('cfg-autolabel-imgsz').value, 10);
  const device = document.getElementById('cfg-autolabel-device').value.trim();
  const iou = parseFloat(document.getElementById('cfg-autolabel-iou').value);
  const max_det = parseInt(document.getElementById('cfg-autolabel-max-det').value, 10);
  const pretrained_fallback = document.getElementById('cfg-autolabel-pretrained-fallback').value.trim();
  const classesText = document.getElementById('cfg-classes-list').value.trim();
  const classes = classesText ? classesText.split('\n').map(c => c.trim()).filter(Boolean) : ['object'];

  const payload = {
    params: {
      versions: { prev, new: newVer }
    },
    autolabel: {
      CONF_HIGH: confHigh,
      CONF_LOW: confLow,
      imgsz: imgsz,
      device: device,
      iou: iou,
      max_det: max_det,
      pretrained_fallback: pretrained_fallback,
      classes: classes,
      paths: {
        incoming: "data/raw/incoming",
        archive: "data/raw/archive",
        auto_accepted: "data/labeled/labelme_json/auto_accepted",
        needs_review: "data/labeled/labelme_json/needs_review",
        reviewed: "data/labeled/labelme_json/reviewed"
      }
    }
  };

  try {
    const res = await fetch('/api/configs', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(payload)
    });
    const result = await safeJson(res);
    alert('Lưu cấu hình Autolabel & Versions thành công!');
    fetchPipelineStatus();
  } catch (err) {
    alert('Lỗi lưu cấu hình: ' + err.message);
  }
}

async function saveTrainingConfig() {
  const epochs = parseInt(document.getElementById('cfg-train-epochs').value, 10);
  const imgsz = parseInt(document.getElementById('cfg-train-imgsz').value, 10);
  const batch = parseInt(document.getElementById('cfg-train-batch').value, 10);
  const lr0 = parseFloat(document.getElementById('cfg-train-lr0').value);
  const lrf = parseFloat(document.getElementById('cfg-train-lrf').value);
  const patience = parseInt(document.getElementById('cfg-train-patience').value, 10);
  const workers = parseInt(document.getElementById('cfg-train-workers').value, 10);
  const train_device = document.getElementById('cfg-train-device').value.trim();
  const seed = parseInt(document.getElementById('cfg-train-seed').value, 10);
  const pretrained_fallback = document.getElementById('cfg-train-pretrained-fallback').value.trim();
  const optimizer = document.getElementById('cfg-train-optimizer').value;
  const threshold = parseFloat(document.getElementById('cfg-eval-threshold').value);
  const eval_imgsz = parseInt(document.getElementById('cfg-eval-imgsz').value, 10);
  const eval_device = document.getElementById('cfg-eval-device').value.trim();
  const holdout_data_yaml = document.getElementById('cfg-eval-holdout-data-yaml').value.trim();

  // Convert device to int if numeric
  const parseDevice = (dev) => isNaN(dev) ? dev : parseInt(dev, 10);

  const payload = {
    training: {
      training: {
        epochs, imgsz, batch, optimizer, lr0, lrf, patience, workers, device: parseDevice(train_device), seed,
        pretrained_fallback
      },
      evaluation: {
        threshold, imgsz: eval_imgsz, device: parseDevice(eval_device), holdout_data_yaml
      },
      mlflow: {
        tracking_uri: "file:./mlruns", experiment_name: "yolo-auto-training"
      },
      paths: {
        models_dir: "models", current_symlink: "models/current", runs_dir: "runs/train", datasets_dir: "data/datasets"
      }
    }
  };

  try {
    const res = await fetch('/api/configs', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(payload)
    });
    alert('Lưu cấu hình Training thành công!');
  } catch (err) {
    alert('Lỗi lưu cấu hình: ' + err.message);
  }
}

// Trigger Pipeline Step
async function triggerStep(step) {
  try {
    const res = await fetch('/api/pipeline/run-step', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ step })
    });
    const data = await safeJson(res);
    if (res.ok) {
      alert(`Đã khởi chạy bước: ${data.step}`);
      fetchPipelineStatus();
    } else {
      alert(`Lỗi: ${data.detail}`);
    }
  } catch (err) {
    alert('Lỗi kết nối server: ' + err.message);
  }
}

// Fetch logs
async function fetchLogs() {
  try {
    const res = await fetch('/api/pipeline/logs');
    const data = await safeJson(res);
    const consoleEl = document.getElementById('console-logs');
    if (consoleEl && data.logs) {
      consoleEl.innerText = data.logs;
      consoleEl.scrollTop = consoleEl.scrollHeight;
    }
  } catch (err) {
    // silent
  }
}

function clearConsole() {
  document.getElementById('console-logs').innerText = 'Console cleared...';
}

// File Upload / Dropzone
function initDropzone() {
  const dropzone = document.getElementById('dropzone');
  const fileInput = document.getElementById('file-input');

  dropzone.addEventListener('click', () => fileInput.click());
  dropzone.addEventListener('dragover', (e) => {
    e.preventDefault();
    dropzone.style.borderColor = 'var(--accent-primary)';
  });
  dropzone.addEventListener('dragleave', () => {
    dropzone.style.borderColor = 'var(--border-color)';
  });
  dropzone.addEventListener('drop', (e) => {
    e.preventDefault();
    dropzone.style.borderColor = 'var(--border-color)';
    if (e.dataTransfer.files.length) {
      uploadFiles(e.dataTransfer.files);
    }
  });

  fileInput.addEventListener('change', () => {
    if (fileInput.files.length) uploadFiles(fileInput.files);
  });
}

async function uploadFiles(files) {
  const formData = new FormData();
  for (let i = 0; i < files.length; i++) {
    formData.append('files', files[i]);
  }

  const msgEl = document.getElementById('upload-status-msg');
  msgEl.className = 'alert-msg';
  msgEl.innerText = 'Đang tải lên dữ liệu...';

  try {
    const res = await fetch('/api/upload', {
      method: 'POST',
      body: formData
    });
    const result = await safeJson(res);
    if (res.ok) {
      msgEl.innerText = `Đã tải lên ${result.count} ảnh thành công vào data/raw/incoming/`;
      fetchPipelineStatus();
    } else {
      msgEl.innerText = `Lỗi: ${result.detail}`;
    }
  } catch (err) {
    msgEl.innerText = `Lỗi upload: ${err.message}`;
  }
}

// Human Review Queue
async function loadReviewQueue() {
  try {
    const res = await fetch('/api/review/list');
    const data = await safeJson(res);
    currentReviewItems = data.items || [];
    document.getElementById('review-count-badge').innerText = `${currentReviewItems.length} ảnh`;
    
    renderReviewFileList(currentReviewItems);
  } catch (err) {
    console.error('Error loading review queue:', err);
  }
}

function renderReviewFileList(items) {
  const listEl = document.getElementById('review-file-list');
  listEl.innerHTML = '';

  if (!items.length) {
    listEl.innerHTML = '<div class="empty-state">Hàng chờ kiểm duyệt đang trống 🎉</div>';
    return;
  }

  items.forEach(item => {
    const div = document.createElement('div');
    div.className = 'review-file-item' + (selectedReviewItem === item.filename ? ' active' : '');
    div.innerHTML = `
      <span><i class="fa-regular fa-image"></i> ${item.filename}</span>
      <span class="badge ${item.shapes_count > 0 ? 'yellow' : 'blue'}">${item.shapes_count} box</span>
    `;
    div.onclick = () => selectReviewItem(item);
    listEl.appendChild(div);
  });
}

function selectReviewItem(item) {
  selectedReviewItem = item.filename;
  document.querySelectorAll('.review-file-item').forEach(el => el.classList.remove('active'));

  document.getElementById('current-review-filename').innerText = item.filename;
  document.getElementById('current-review-info').innerText = `Tệp Labelme JSON: ${item.has_json ? 'Đã có' : 'Chưa có (Cần gán)'}`;

  const imgEl = document.getElementById('review-image');
  imgEl.src = `/api/review/image/${item.filename}`;
  imgEl.onload = () => {
    initCanvasAnnotation(imgEl, item.json_data);
  };
}

function updateClassSelector(classes) {
  const sel = document.getElementById('class-selector');
  if (!sel) return;

  const currentValue = sel.value;
  const currentOptions = Array.from(sel.options).map(opt => opt.value);
  const isIdentical = classes.length === currentOptions.length && classes.every((val, index) => val === currentOptions[index]);

  if (isIdentical) {
    return;
  }

  sel.innerHTML = '';
  classes.forEach(c => {
    const opt = document.createElement('option');
    opt.value = c;
    opt.innerText = c;
    sel.appendChild(opt);
  });

  if (classes.includes(currentValue)) {
    sel.value = currentValue;
  }
}

// Canvas Reviewer & Annotation Logic
// Interactive variables for drawing and editing bounding boxes
let selectedShapeIndex = null;
let drawModeActive = false;
let isDragging = false;
let dragMode = null; // 'draw', 'move', 'resize-NW', 'resize-NE', 'resize-SW', 'resize-SE'
let dragStart = { x: 0, y: 0 };
let dragBoxStartPoints = [];
let tempDrawBox = null;

function initCanvasAnnotation(img, jsonData) {
  const canvas = document.getElementById('annotation-canvas');
  const ctx = canvas.getContext('2d');
  
  canvas.width = img.naturalWidth || 640;
  canvas.height = img.naturalHeight || 480;

  // Scale down for UI fitting if too large
  const containerWidth = document.getElementById('annotation-wrapper').clientWidth - 40;
  const scale = Math.min(1, containerWidth / canvas.width);
  canvas.style.width = `${canvas.width * scale}px`;
  canvas.style.height = `${canvas.height * scale}px`;

  currentShapes = [];
  selectedShapeIndex = null;
  drawModeActive = false;
  const btnAddBox = document.getElementById('btn-add-box');
  if (btnAddBox) {
    btnAddBox.classList.remove('active');
    btnAddBox.style.background = '';
    btnAddBox.style.color = '';
  }

  if (jsonData && jsonData.shapes) {
    currentShapes = jsonData.shapes.map(s => ({
      label: s.label,
      points: s.points,
      confidence: s.confidence || 1.0
    }));
  }

  drawShapesOnCanvas(canvas, ctx, img);
  renderShapesTable();
}

function drawShapesOnCanvas(canvas, ctx, img) {
  ctx.clearRect(0, 0, canvas.width, canvas.height);
  ctx.drawImage(img, 0, 0, canvas.width, canvas.height);

  currentShapes.forEach((s, idx) => {
    const [p1, p2] = s.points;
    const x = Math.min(p1[0], p2[0]);
    const y = Math.min(p1[1], p2[1]);
    const w = Math.abs(p1[0] - p2[0]);
    const h = Math.abs(p1[1] - p2[1]);

    const isSelected = idx === selectedShapeIndex;

    ctx.strokeStyle = isSelected ? '#f59e0b' : '#06b6d4';
    ctx.lineWidth = isSelected ? 4 : 3;
    ctx.strokeRect(x, y, w, h);

    // Label background
    ctx.fillStyle = isSelected ? 'rgba(245, 158, 11, 0.85)' : 'rgba(6, 182, 212, 0.7)';
    const text = `${s.label} (${(s.confidence * 100).toFixed(0)}%)`;
    ctx.font = '14px Inter, sans-serif';
    const textWidth = ctx.measureText(text).width;
    ctx.fillRect(x, y - 24, textWidth + 16, 24);

    // Label text
    ctx.fillStyle = '#ffffff';
    ctx.fillText(text, x + 8, y - 7);

    // If selected, draw handles at corners
    if (isSelected) {
      ctx.fillStyle = '#ffffff';
      ctx.strokeStyle = '#f59e0b';
      ctx.lineWidth = 2;
      
      const handleSize = 8;
      const half = handleSize / 2;
      const corners = [
        [x, y], // NW
        [x + w, y], // NE
        [x, y + h], // SW
        [x + w, y + h] // SE
      ];
      
      corners.forEach(([cx, cy]) => {
        ctx.fillRect(cx - half, cy - half, handleSize, handleSize);
        ctx.strokeRect(cx - half, cy - half, handleSize, handleSize);
      });
    }
  });

  // Draw temporary box if currently drawing
  if (tempDrawBox) {
    const [p1, p2] = tempDrawBox.points;
    const x = Math.min(p1[0], p2[0]);
    const y = Math.min(p1[1], p2[1]);
    const w = Math.abs(p1[0] - p2[0]);
    const h = Math.abs(p1[1] - p2[1]);

    ctx.strokeStyle = '#f43f5e'; // rose color for drawing
    ctx.lineWidth = 2;
    ctx.setLineDash([6, 4]);
    ctx.strokeRect(x, y, w, h);
    ctx.setLineDash([]);
  }
}

function selectShape(idx) {
  selectedShapeIndex = idx;
  const img = document.getElementById('review-image');
  const canvas = document.getElementById('annotation-canvas');
  drawShapesOnCanvas(canvas, canvas.getContext('2d'), img);
  renderShapesTable();
}

function renderShapesTable() {
  const tbody = document.getElementById('shapes-table-body');
  tbody.innerHTML = '';

  if (!currentShapes.length) {
    tbody.innerHTML = '<tr><td colspan="5" class="text-center">Chưa có khung nhãn nào</td></tr>';
    return;
  }

  currentShapes.forEach((s, idx) => {
    const [p1, p2] = s.points;
    const coords = `[${p1[0].toFixed(0)}, ${p1[1].toFixed(0)}] -> [${p2[0].toFixed(0)}, ${p2[1].toFixed(0)}]`;
    const tr = document.createElement('tr');
    
    // Highlight selected shape row
    if (idx === selectedShapeIndex) {
      tr.style.background = 'rgba(245, 158, 11, 0.15)';
      tr.style.borderLeft = '3px solid var(--accent-amber)';
    }

    tr.style.cursor = 'pointer';
    tr.onclick = (e) => {
      if (e.target.closest('button')) return;
      selectShape(idx);
    };

    tr.innerHTML = `
      <td>${idx + 1}</td>
      <td><strong style="color:var(--accent-cyan);">${s.label}</strong></td>
      <td><code>${coords}</code></td>
      <td>${(s.confidence * 100).toFixed(1)}%</td>
      <td><button class="btn btn-sm btn-outline" onclick="deleteShape(${idx})"><i class="fa-solid fa-trash"></i> Xóa</button></td>
    `;
    tbody.appendChild(tr);
  });
}

function deleteShape(idx) {
  currentShapes.splice(idx, 1);
  if (selectedShapeIndex === idx) {
    selectedShapeIndex = null;
  } else if (selectedShapeIndex > idx) {
    selectedShapeIndex--;
  }
  const img = document.getElementById('review-image');
  const canvas = document.getElementById('annotation-canvas');
  drawShapesOnCanvas(canvas, canvas.getContext('2d'), img);
  renderShapesTable();
}

// Canvas interactions mouse mapping and hit testing
function getCanvasMouseCoords(e, canvas) {
  const rect = canvas.getBoundingClientRect();
  const scaleX = canvas.width / rect.width;
  const scaleY = canvas.height / rect.height;
  return {
    x: (e.clientX - rect.left) * scaleX,
    y: (e.clientY - rect.top) * scaleY
  };
}

function checkHandleHit(x, y, points) {
  const [p1, p2] = points;
  const corners = {
    'resize-NW': { x: p1[0], y: p1[1] },
    'resize-NE': { x: p2[0], y: p1[1] },
    'resize-SW': { x: p1[0], y: p2[1] },
    'resize-SE': { x: p2[0], y: p2[1] }
  };
  const threshold = 10;
  for (const [mode, pt] of Object.entries(corners)) {
    const dist = Math.hypot(x - pt.x, y - pt.y);
    if (dist <= threshold) {
      return mode;
    }
  }
  return null;
}

function checkInsideBox(x, y, points) {
  const [p1, p2] = points;
  const xmin = Math.min(p1[0], p2[0]);
  const xmax = Math.max(p1[0], p2[0]);
  const ymin = Math.min(p1[1], p2[1]);
  const ymax = Math.max(p1[1], p2[1]);
  return x >= xmin && x <= xmax && y >= ymin && y <= ymax;
}

function initCanvasInteractionEvents() {
  const canvas = document.getElementById('annotation-canvas');
  const btnAddBox = document.getElementById('btn-add-box');

  // Handle Delete/Backspace keyboard shortcut to delete selected box
  document.addEventListener('keydown', (e) => {
    if (selectedReviewItem && selectedShapeIndex !== null) {
      const activeEl = document.activeElement;
      if (activeEl && (activeEl.tagName === 'INPUT' || activeEl.tagName === 'TEXTAREA' || activeEl.tagName === 'SELECT')) {
        return;
      }
      if (e.key === 'Delete' || e.key === 'Backspace') {
        e.preventDefault();
        deleteShape(selectedShapeIndex);
      }
    }
  });

  if (btnAddBox) {
    btnAddBox.addEventListener('click', () => {
      drawModeActive = !drawModeActive;
      if (drawModeActive) {
        btnAddBox.classList.add('active');
        btnAddBox.style.background = 'var(--accent-amber)';
        btnAddBox.style.color = '#fff';
        canvas.style.cursor = 'crosshair';
      } else {
        btnAddBox.classList.remove('active');
        btnAddBox.style.background = '';
        btnAddBox.style.color = '';
        canvas.style.cursor = 'default';
      }
    });
  }

  canvas.addEventListener('mousedown', (e) => {
    if (!selectedReviewItem) return;
    const coords = getCanvasMouseCoords(e, canvas);

    if (selectedShapeIndex !== null) {
      const shape = currentShapes[selectedShapeIndex];
      const hitHandle = checkHandleHit(coords.x, coords.y, shape.points);
      if (hitHandle) {
        isDragging = true;
        dragMode = hitHandle;
        dragStart = coords;
        dragBoxStartPoints = JSON.parse(JSON.stringify(shape.points));
        return;
      }
    }

    let clickedShapeIndex = null;
    for (let i = currentShapes.length - 1; i >= 0; i--) {
      if (checkInsideBox(coords.x, coords.y, currentShapes[i].points)) {
        clickedShapeIndex = i;
        break;
      }
    }

    if (clickedShapeIndex !== null) {
      selectedShapeIndex = clickedShapeIndex;
      isDragging = true;
      dragMode = 'move';
      dragStart = coords;
      dragBoxStartPoints = JSON.parse(JSON.stringify(currentShapes[clickedShapeIndex].points));
      drawModeActive = false;
      if (btnAddBox) {
        btnAddBox.classList.remove('active');
        btnAddBox.style.background = '';
        btnAddBox.style.color = '';
      }
      canvas.style.cursor = 'move';
      drawShapesOnCanvas(canvas, canvas.getContext('2d'), document.getElementById('review-image'));
      renderShapesTable();
      return;
    }

    if (drawModeActive) {
      isDragging = true;
      dragMode = 'draw';
      dragStart = coords;
      tempDrawBox = {
        label: document.getElementById('class-selector').value || 'object',
        points: [[coords.x, coords.y], [coords.x, coords.y]],
        confidence: 1.0
      };
      return;
    }

    selectedShapeIndex = null;
    drawShapesOnCanvas(canvas, canvas.getContext('2d'), document.getElementById('review-image'));
    renderShapesTable();
  });

  canvas.addEventListener('mousemove', (e) => {
    if (!selectedReviewItem) return;
    const coords = getCanvasMouseCoords(e, canvas);

    if (!isDragging) {
      let hoverHandle = null;
      if (selectedShapeIndex !== null) {
        hoverHandle = checkHandleHit(coords.x, coords.y, currentShapes[selectedShapeIndex].points);
      }
      if (hoverHandle) {
        if (hoverHandle === 'resize-NW' || hoverHandle === 'resize-SE') {
          canvas.style.cursor = 'nwse-resize';
        } else {
          canvas.style.cursor = 'nesw-resize';
        }
      } else {
        let overBox = false;
        for (let i = 0; i < currentShapes.length; i++) {
          if (checkInsideBox(coords.x, coords.y, currentShapes[i].points)) {
            overBox = true;
            break;
          }
        }
        if (overBox) {
          canvas.style.cursor = 'pointer';
        } else if (drawModeActive) {
          canvas.style.cursor = 'crosshair';
        } else {
          canvas.style.cursor = 'default';
        }
      }
      return;
    }

    const dx = coords.x - dragStart.x;
    const dy = coords.y - dragStart.y;
    const img = document.getElementById('review-image');

    if (dragMode === 'draw') {
      tempDrawBox.points[1] = [coords.x, coords.y];
      drawShapesOnCanvas(canvas, canvas.getContext('2d'), img);
    } else if (dragMode === 'move') {
      const p1 = dragBoxStartPoints[0];
      const p2 = dragBoxStartPoints[1];
      
      let newX1 = p1[0] + dx;
      let newY1 = p1[1] + dy;
      let newX2 = p2[0] + dx;
      let newY2 = p2[1] + dy;

      const boxW = Math.abs(p2[0] - p1[0]);
      const boxH = Math.abs(p2[1] - p1[1]);
      
      if (newX1 < 0) { newX1 = 0; newX2 = boxW; }
      if (newY1 < 0) { newY1 = 0; newY2 = boxH; }
      if (newX2 > canvas.width) { newX2 = canvas.width; newX1 = canvas.width - boxW; }
      if (newY2 > canvas.height) { newY2 = canvas.height; newY1 = canvas.height - boxH; }

      currentShapes[selectedShapeIndex].points = [[newX1, newY1], [newX2, newY2]];
      drawShapesOnCanvas(canvas, canvas.getContext('2d'), img);
    } else if (dragMode.startsWith('resize-')) {
      const p1 = dragBoxStartPoints[0];
      const p2 = dragBoxStartPoints[1];
      
      let xmin = p1[0];
      let ymin = p1[1];
      let xmax = p2[0];
      let ymax = p2[1];

      if (dragMode === 'resize-NW') {
        xmin = Math.max(0, Math.min(xmax - 5, p1[0] + dx));
        ymin = Math.max(0, Math.min(ymax - 5, p1[1] + dy));
      } else if (dragMode === 'resize-NE') {
        xmax = Math.min(canvas.width, Math.max(xmin + 5, p2[0] + dx));
        ymin = Math.max(0, Math.min(ymax - 5, p1[1] + dy));
      } else if (dragMode === 'resize-SW') {
        xmin = Math.max(0, Math.min(xmax - 5, p1[0] + dx));
        ymax = Math.min(canvas.height, Math.max(ymin + 5, p2[1] + dy));
      } else if (dragMode === 'resize-SE') {
        xmax = Math.min(canvas.width, Math.max(xmin + 5, p2[0] + dx));
        ymax = Math.min(canvas.height, Math.max(ymin + 5, p2[1] + dy));
      }

      currentShapes[selectedShapeIndex].points = [[xmin, ymin], [xmax, ymax]];
      drawShapesOnCanvas(canvas, canvas.getContext('2d'), img);
    }
  });

  canvas.addEventListener('mouseup', () => {
    if (!isDragging) return;
    isDragging = false;

    const img = document.getElementById('review-image');

    if (dragMode === 'draw') {
      const p1 = tempDrawBox.points[0];
      const p2 = tempDrawBox.points[1];
      const w = Math.abs(p1[0] - p2[0]);
      const h = Math.abs(p1[1] - p2[1]);

      if (w > 5 && h > 5) {
        const normalizedPoints = [
          [Math.min(p1[0], p2[0]), Math.min(p1[1], p2[1])],
          [Math.max(p1[0], p2[0]), Math.max(p1[1], p2[1])]
        ];
        tempDrawBox.points = normalizedPoints;
        currentShapes.push(tempDrawBox);
        selectedShapeIndex = currentShapes.length - 1;
      }
      tempDrawBox = null;
      
      drawModeActive = false;
      if (btnAddBox) {
        btnAddBox.classList.remove('active');
        btnAddBox.style.background = '';
        btnAddBox.style.color = '';
      }
    } else if (dragMode === 'move' || dragMode.startsWith('resize-')) {
      const shape = currentShapes[selectedShapeIndex];
      const [p1, p2] = shape.points;
      shape.points = [
        [Math.min(p1[0], p2[0]), Math.min(p1[1], p2[1])],
        [Math.max(p1[0], p2[0]), Math.max(p1[1], p2[1])]
      ];
    }

    dragMode = null;
    drawShapesOnCanvas(canvas, canvas.getContext('2d'), img);
    renderShapesTable();
  });
}

async function saveReview() {
  if (!selectedReviewItem) {
    alert('Vui lòng chọn một ảnh để duyệt!');
    return;
  }

  const img = document.getElementById('review-image');
  const payload = {
    image_name: selectedReviewItem,
    shapes: currentShapes.map(s => ({
      label: s.label,
      points: s.points,
      group_id: null,
      shape_type: "rectangle",
      flags: {}
    })),
    image_width: img.naturalWidth,
    image_height: img.naturalHeight
  };

  try {
    const res = await fetch('/api/review/save', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(payload)
    });
    const result = await safeJson(res);
    if (res.ok) {
      alert(result.message);
      selectedReviewItem = null;
      loadReviewQueue();
      fetchPipelineStatus();
    } else {
      alert('Lỗi lưu review: ' + result.detail);
    }
  } catch (err) {
    alert('Lỗi kết nối: ' + err.message);
  }
}

// Regression Gate & Evaluation Tab
function updateEvalTab() {
  if (!statusData) return;
  const evalData = statusData.latest_eval;

  document.getElementById('eval-new-ver').innerText = statusData.versions.new;
  document.getElementById('eval-old-ver').innerText = statusData.versions.prev;

  const badge = document.getElementById('gate-decision-badge');
  const newMap = document.getElementById('val-new-map');
  const oldMap = document.getElementById('val-old-map');
  const deltaMap = document.getElementById('val-delta-map');
  const thresh = document.getElementById('val-threshold');

  if (evalData) {
    newMap.innerText = evalData.new_mAP50 !== undefined ? evalData.new_mAP50.toFixed(4) : '--';
    oldMap.innerText = evalData.old_mAP50 !== undefined ? evalData.old_mAP50.toFixed(4) : '--';
    deltaMap.innerText = evalData.delta_mAP50 !== undefined ? evalData.delta_mAP50.toFixed(4) : '--';
    thresh.innerText = evalData.threshold !== undefined ? evalData.threshold : '0.01';

    if (evalData.decision === 'promote') {
      badge.className = 'gate-status-badge promote';
      badge.innerHTML = '<i class="fa-solid fa-circle-check"></i> PROMOTE PASSED';
      document.getElementById('promotion-action-bar').className = 'action-bar-promote';
      document.getElementById('promote-title').innerText = 'Mô hình mới đáp ứng tiêu chuẩn sản xuất!';
    } else {
      badge.className = 'gate-status-badge block';
      badge.innerHTML = '<i class="fa-solid fa-triangle-exclamation"></i> GATE BLOCKED';
      document.getElementById('promotion-action-bar').className = 'action-bar-promote hidden';
    }

    renderMapChart(evalData.old_mAP50 || 0, evalData.new_mAP50 || 0);
  } else {
    badge.className = 'gate-status-badge';
    badge.innerText = 'Chưa có kết quả eval';
  }
}

function renderMapChart(oldMap, newMap) {
  const ctx = document.getElementById('mapChart').getContext('2d');
  if (mapChart) mapChart.destroy();

  mapChart = new Chart(ctx, {
    type: 'bar',
    data: {
      labels: ['Mô hình cũ (models/current)', 'Mô hình mới (Fine-tuned)'],
      datasets: [{
        label: 'mAP50 (Fixed Holdout Test Set)',
        data: [oldMap, newMap],
        backgroundColor: ['rgba(99, 102, 241, 0.6)', 'rgba(16, 185, 129, 0.6)'],
        borderColor: ['#6366f1', '#10b981'],
        borderWidth: 2
      }]
    },
    options: {
      responsive: true,
      maintainAspectRatio: false,
      scales: {
        y: { beginAtZero: true, max: 1.0, grid: { color: 'rgba(255,255,255,0.05)' } },
        x: { grid: { color: 'rgba(255,255,255,0.05)' } }
      }
    }
  });
}

// Promote Model
async function promoteCurrentModel() {
  if (!statusData) return;
  const targetVer = statusData.versions.new;
  if (!confirm(`Bạn có chắc chắn muốn promote mô hình phiên bản ${targetVer} lên models/current?`)) return;

  try {
    const res = await fetch('/api/promote', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ version: targetVer, create_tags: true })
    });
    const result = await safeJson(res);
    if (res.ok) {
      alert(result.message);
      fetchPipelineStatus();
      fetchHistory();
    } else {
      alert('Lỗi promote: ' + result.detail);
    }
  } catch (err) {
    alert('Lỗi kết nối: ' + err.message);
  }
}

// History & Rollback
async function fetchHistory() {
  try {
    const res = await fetch('/api/history');
    const data = await safeJson(res);
    renderHistoryTable(data.versions, data.current);
  } catch (err) {
    console.error('Error fetching history:', err);
  }
}

function renderHistoryTable(versions, currentTarget) {
  const tbody = document.getElementById('history-table-body');
  tbody.innerHTML = '';

  if (!versions.length) {
    tbody.innerHTML = '<tr><td colspan="6" class="text-center">Chưa có phiên bản nào được tạo</td></tr>';
    return;
  }

  versions.forEach(v => {
    const isCurrent = currentTarget && currentTarget.includes(v.version);
    const tr = document.createElement('tr');
    tr.innerHTML = `
      <td><strong>${v.version}</strong> ${isCurrent ? '<span class="badge blue">Sản xuất (current)</span>' : ''}</td>
      <td>${v.size_mb} MB</td>
      <td>${v.eval ? (v.eval.new_mAP50 ? v.eval.new_mAP50.toFixed(4) : '--') : '--'}</td>
      <td>${v.has_weights ? '<span class="badge green">Weights Available</span>' : '<span class="badge red">Missing</span>'}</td>
      <td>${v.eval ? (v.eval.decision === 'promote' ? '<span class="badge green">Pass</span>' : '<span class="badge red">Block</span>') : '--'}</td>
      <td>
        ${!isCurrent ? `<button class="btn btn-sm btn-outline" onclick="rollbackToVersion('${v.version}')"><i class="fa-solid fa-rotate-left"></i> Rollback tới phiên bản này</button>` : '<em>Đang active</em>'}
      </td>
    `;
    tbody.appendChild(tr);
  });
}

async function rollbackToVersion(version) {
  if (!confirm(`Bạn có chắc chắn muốn Rollback mô hình sản xuất về phiên bản ${version}?`)) return;

  try {
    const res = await fetch('/api/promote', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ version, create_tags: false })
    });
    const result = await safeJson(res);
    if (res.ok) {
      alert(`Đã rollback models/current thành công về ${version}`);
      fetchPipelineStatus();
      fetchHistory();
    } else {
      alert('Lỗi Rollback: ' + result.detail);
    }
  } catch (err) {
    alert('Lỗi kết nối: ' + err.message);
  }
}

function initEvents() {
  document.getElementById('btn-refresh-status').addEventListener('click', () => {
    fetchPipelineStatus();
    fetchConfigs();
    fetchHistory();
  });

  document.getElementById('btn-run-full-pipeline').addEventListener('click', () => triggerStep('dvc_repro'));
  document.getElementById('btn-save-review').addEventListener('click', saveReview);
  
  // Register Canvas interaction events
  initCanvasInteractionEvents();
}
