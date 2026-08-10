import { useCallback, useEffect, useRef, useState } from 'react';
import { CircleMarker, MapContainer, Popup, TileLayer, useMap } from 'react-leaflet';
import 'leaflet/dist/leaflet.css';

const PREDICTION_API_URL = '/predict';
const CALIBRATE_API_URL  = '/calibrate';

const A4_WIDTH_MM = 210;
const MIN_MARKER_DISTANCE_M = 5;   // don't add new marker within 5 m of an existing one
const MIN_CONFIRM_FRAMES    = 2;   // pothole must appear in N consecutive frames before marking

// Haversine distance between two GPS coords in metres
function haversineM(lat1, lon1, lat2, lon2) {
  const R = 6_371_000;
  const dLat = (lat2 - lat1) * Math.PI / 180;
  const dLon = (lon2 - lon1) * Math.PI / 180;
  const a = Math.sin(dLat / 2) ** 2
    + Math.cos(lat1 * Math.PI / 180) * Math.cos(lat2 * Math.PI / 180) * Math.sin(dLon / 2) ** 2;
  return R * 2 * Math.atan2(Math.sqrt(a), Math.sqrt(1 - a));
}

// ---------------------------------------------------------------------------
// Severity helpers
// ---------------------------------------------------------------------------
// Pothole severity color config
const SEVERITY_CONFIG = {
  low:      { label: 'Small',    color: '#16a34a', bg: '#dcfce7', border: '#86efac', textColor: '#14532d' },
  moderate: { label: 'Medium',   color: '#d97706', bg: '#fef3c7', border: '#fcd34d', textColor: '#78350f' },
  high:     { label: 'Large',    color: '#ea580c', bg: '#ffedd5', border: '#fdba74', textColor: '#7c2d12' },
  critical: { label: 'Critical', color: '#dc2626', bg: '#fee2e2', border: '#fca5a5', textColor: '#7f1d1d' },
};

// Obstacle type color config
const OBSTACLE_CONFIG = {
  cone:    { label: 'Cone',    color: '#f59e0b', bg: '#fffbeb', border: '#fde68a', textColor: '#78350f', mapColor: '#f59e0b' },
  barrel:  { label: 'Barrel', color: '#8b5cf6', bg: '#f5f3ff', border: '#c4b5fd', textColor: '#4c1d95', mapColor: '#8b5cf6' },
  barrier: { label: 'Barrier',color: '#f97316', bg: '#fff7ed', border: '#fed7aa', textColor: '#7c2d12', mapColor: '#f97316' },
};

// Returns display config for any detection (pothole or obstacle)
function getDetectionConfig(det) {
  if (det.detection_type === 'obstacle') {
    return OBSTACLE_CONFIG[det.label] ?? {
      label: det.label ?? 'Obstacle',
      color: '#f97316', bg: '#fff7ed', border: '#fed7aa', textColor: '#7c2d12', mapColor: '#f97316',
    };
  }
  return SEVERITY_CONFIG[det.severity] ?? SEVERITY_CONFIG.low;
}

function getSeverityConfig(severity) {
  return SEVERITY_CONFIG[severity] ?? SEVERITY_CONFIG.low;
}

// ---------------------------------------------------------------------------
// Web Audio alert beep
// ---------------------------------------------------------------------------
function playAlertBeep(ctx) {
  if (!ctx) return;
  const osc  = ctx.createOscillator();
  const gain = ctx.createGain();
  osc.connect(gain);
  gain.connect(ctx.destination);
  osc.type      = 'sine';
  osc.frequency.setValueAtTime(880, ctx.currentTime);
  osc.frequency.exponentialRampToValueAtTime(440, ctx.currentTime + 0.25);
  gain.gain.setValueAtTime(0.45, ctx.currentTime);
  gain.gain.exponentialRampToValueAtTime(0.001, ctx.currentTime + 0.45);
  osc.start(ctx.currentTime);
  osc.stop(ctx.currentTime + 0.5);
}

// ---------------------------------------------------------------------------
// Auto-panning helper — moves map when vehicle location changes
// ---------------------------------------------------------------------------
function MapPanner({ center }) {
  const map = useMap();
  useEffect(() => {
    if (center) map.flyTo(center, map.getZoom(), { animate: true, duration: 0.8 });
  }, [center, map]);
  return null;
}

// ---------------------------------------------------------------------------
// Mini map
// ---------------------------------------------------------------------------
const FALLBACK_CENTER = [30.3398, 76.3869];

function MiniMap({ markers, liveLocation, onRemoveMarker }) {
  const mapCenter = liveLocation
    ? [liveLocation.latitude, liveLocation.longitude]
    : FALLBACK_CENTER;

  return (
    <div className="cam-map-wrap">
      <MapContainer center={mapCenter} zoom={16} scrollWheelZoom preferCanvas className="cam-map">
        <TileLayer
          attribution='&copy; <a href="https://www.openstreetmap.org/copyright">OpenStreetMap</a> contributors'
          url="https://{s}.tile.openstreetmap.org/{z}/{x}/{y}.png"
        />

        {/* Auto-pan map to follow vehicle */}
        {liveLocation && <MapPanner center={mapCenter} />}

        {/* Blue dot = current vehicle position */}
        {liveLocation && (
          <CircleMarker
            center={mapCenter}
            radius={10}
            pathOptions={{ color: '#1d4ed8', fillColor: '#3b82f6', fillOpacity: 0.9, weight: 3 }}
          >
            <Popup><strong>📍 You are here</strong><br />
              <small>{liveLocation.latitude.toFixed(5)}, {liveLocation.longitude.toFixed(5)}</small>
            </Popup>
          </CircleMarker>
        )}

        {/* Markers: red=pothole, orange=barrier, yellow=cone, purple=barrel */}
        {markers.map((m, i) => {
          const isObstacle  = m.detection_type === 'obstacle';
          const obsColors   = { cone: '#f59e0b', barrel: '#8b5cf6', barrier: '#f97316' };
          const fillColor   = isObstacle ? (obsColors[m.label] ?? '#f97316') : '#ef4444';
          const borderColor = isObstacle ? (obsColors[m.label] ?? '#ea580c') : '#dc2626';
          const emoji       = isObstacle ? '\uD83D\uDEA7' : '\uD83D\uDD73';
          const title       = isObstacle
            ? `${(m.label ?? 'obstacle').charAt(0).toUpperCase() + (m.label ?? 'obstacle').slice(1)} #${i + 1}`
            : `Pothole #${i + 1}`;
          return (
            <CircleMarker
              key={m.id}
              center={[m.lat, m.lng]}
              radius={isObstacle ? 7 : 8}
              pathOptions={{ color: borderColor, fillColor, fillOpacity: 0.85, weight: 2 }}
            >
              <Popup>
                <div style={{ minWidth: 150 }}>
                  <strong>{emoji} {title}</strong><br />
                  {isObstacle
                    ? <span>Type: <b>{m.label}</b></span>
                    : <span>Severity: <b>{m.severity}</b></span>
                  }<br />
                  <span>Confidence: {(m.confidence ?? 0).toFixed(2)}</span><br />
                  {m.width_cm && <span>Size: {m.width_cm}x{m.height_cm} cm</span>}<br />
                  <small style={{ color: '#6b7280' }}>{m.lat.toFixed(5)}, {m.lng.toFixed(5)}</small><br />
                  <button
                    onClick={() => onRemoveMarker(m.id)}
                    style={{
                      marginTop: 6, width: '100%', background: fillColor,
                      color: '#fff', border: 'none', borderRadius: 6,
                      padding: '4px 8px', cursor: 'pointer', fontWeight: 700, fontSize: '0.8rem'
                    }}
                  >Remove</button>
                </div>
              </Popup>
            </CircleMarker>
          );
        })}

      </MapContainer>
    </div>
  );
}

// ---------------------------------------------------------------------------
// Calibration Wizard Component
// ---------------------------------------------------------------------------
function CalibrationWizard({ onCalibrated, stream }) {
  const canvasRef    = useRef(null);
  const overlayRef   = useRef(null);

  const [step,       setStep]       = useState('method');
  const [capturedImg,setCapturedImg]= useState(null);
  const [imgSize,    setImgSize]    = useState({ w: 0, h: 0 });
  const [points,     setPoints]     = useState([]);
  const [refWidth,   setRefWidth]   = useState(A4_WIDTH_MM);
  const [error,      setError]      = useState('');
  const [loading,    setLoading]    = useState(false);
  const [result,     setResult]     = useState(null);

  // FOV method state — read saved values from localStorage, fall back to defaults
  const [fov,       setFov]       = useState(() => Number(localStorage.getItem('calib_fov')       || 70));
  const [camHeight, setCamHeight] = useState(() => Number(localStorage.getItem('calib_height')    || 1.2));
  const [tiltAngle, setTiltAngle] = useState(() => Number(localStorage.getItem('calib_tilt')      || 20));
  const [camReady,  setCamReady]  = useState(false);

  // Callback ref: attaches stream immediately when <video> mounts in DOM
  const liveVideoRef = useCallback(node => {
    if (node && stream) {
      node.srcObject = stream;
      node.play().catch(() => {});
    }
  }, [stream]);

  // Separate mutable ref for captureFrame to read videoWidth/Height
  const liveVideoElRef = useRef(null);
  const combinedVideoRef = useCallback(node => {
    liveVideoElRef.current = node;
    liveVideoRef(node);
  }, [liveVideoRef]);

  // FOV-based calibration: compute mm/px at a reference distance
  // Corrected FOV formula accounting for tilt angle
  // θ = tilt from vertical (0° = straight down, 90° = horizontal)
  // At tilt θ, the line-of-sight to road-center = H / cos(θ)
  // Road width visible = 2 × (H / cos(θ)) × tan(FOV/2)
  function computeFovMmPerPixel(fovDeg, heightM, tiltDeg) {
    const halfFovRad  = (fovDeg  / 2) * Math.PI / 180;
    const tiltRad     = tiltDeg       * Math.PI / 180;
    // Effective slant distance to road surface at frame center
    const effectiveDist = heightM / Math.cos(tiltRad);      // H / cos(θ)
    const roadWidthM    = 2 * effectiveDist * Math.tan(halfFovRad);
    const w = liveVideoElRef.current?.videoWidth || 1280;
    return (roadWidthM * 1000) / w;   // mm per pixel
  }

  function handleFovConfirm() {
    const mpp = computeFovMmPerPixel(fov, camHeight, tiltAngle);
    // Persist values so next calibration starts with same settings
    localStorage.setItem('calib_fov',    fov);
    localStorage.setItem('calib_height', camHeight);
    localStorage.setItem('calib_tilt',   tiltAngle);
    setResult({ mm_per_pixel: mpp, real_width_mm: null, method: 'fov',
                fov, camHeight, tiltAngle });
    onCalibrated(mpp);
    setStep('done');
  }

  function captureFrame() {
    const video = liveVideoElRef.current;
    if (!video || !video.videoWidth || video.readyState < 2) {
      setError('Camera not ready — wait a second and try again.');
      return;
    }
    const w = video.videoWidth;
    const h = video.videoHeight;
    const canvas = canvasRef.current;
    canvas.width  = w;
    canvas.height = h;
    canvas.getContext('2d').drawImage(video, 0, 0, w, h);
    setCapturedImg(canvas.toDataURL('image/jpeg', 0.9));
    setImgSize({ w, h });
    setPoints([]);
    setError('');
    setStep('click');
  }

  function handleImgClick(e) {
    if (points.length >= 4) return;
    const rect = overlayRef.current.getBoundingClientRect();
    const scaleX = imgSize.w / rect.width;
    const scaleY = imgSize.h / rect.height;
    const x = Math.round((e.clientX - rect.left) * scaleX);
    const y = Math.round((e.clientY - rect.top)  * scaleY);
    setPoints(prev => [...prev, [x, y]]);
  }

  async function runCalibration() {
    if (points.length < 4) { setError('Click all 4 corners first!'); return; }
    setLoading(true);
    setError('');
    try {
      const res = await fetch(CALIBRATE_API_URL, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ points, real_width_mm: refWidth }),
      });
      const data = await res.json();
      if (!data.success) { setError(data.error || 'Calibration failed'); return; }
      setResult(data);
      onCalibrated(data.mm_per_pixel);
      setStep('done');
    } catch (err) {
      setError(err.message);
    } finally {
      setLoading(false);
    }
  }

  const LABELS = ['TL', 'TR', 'BR', 'BL'];

  return (
    <div className="calib-wizard">
      <canvas ref={canvasRef} style={{ display: 'none' }} />

      {/* ── Step: Method selection ── */}
      {step === 'method' && (
        <div className="calib-step">
          <div className="calib-icon">📐</div>
          <h2 className="calib-title">Choose Calibration Method</h2>
          <p className="calib-desc">How do you want to calibrate the camera for accurate size measurements?</p>

          <div className="calib-method-grid">
            {/* Option 1: A4 Paper */}
            <div className="calib-method-card" onClick={() => setStep('capture')}>
              <div className="calib-method-icon">📄</div>
              <h3 className="calib-method-title">A4 Paper</h3>
              <p className="calib-method-desc">
                Place A4 paper on road, click 4 corners.<br />
                <strong>Most accurate.</strong> Best for mounted cameras (dashcam, tripod).
              </p>
              <span className="calib-method-badge calib-method-badge--green">Most Accurate</span>
            </div>

            {/* Option 2: FOV Quick Setup */}
            <div className="calib-method-card" onClick={() => setStep('fov')}>
              <div className="calib-method-icon">📷</div>
              <h3 className="calib-method-title">Quick Setup</h3>
              <p className="calib-method-desc">
                Enter camera FOV and height above road.<br />
                <strong>No paper needed.</strong> Good for handheld use.
              </p>
              <span className="calib-method-badge calib-method-badge--blue">Quick & Easy</span>
            </div>
          </div>
        </div>
      )}

      {/* ── Step: FOV Quick Setup (with tilt angle) ── */}
      {step === 'fov' && (
        <div className="calib-step">
          <div className="calib-icon">📷</div>
          <h2 className="calib-title">Quick Setup — Camera Info</h2>
          <p className="calib-desc">Enter your camera details. Tilt angle is important for accuracy!</p>

          <div className="calib-fov-form">

            {/* FOV */}
            <div className="calib-fov-row">
              <label className="calib-ref-label">Camera FOV (°)</label>
              <input type="number" className="calib-ref-input" style={{width:72}}
                value={fov} onChange={e => setFov(Number(e.target.value))} min={40} max={120} />
              <span className="calib-ref-unit">
                {fov < 65 ? '📱 Narrow' : fov < 80 ? '📱 Normal phone' : '📱 Wide angle'}
              </span>
            </div>

            {/* Height */}
            <div className="calib-fov-row">
              <label className="calib-ref-label">Camera height (m)</label>
              <input type="number" className="calib-ref-input" style={{width:72}}
                value={camHeight} onChange={e => setCamHeight(Number(e.target.value))}
                min={0.3} max={3.0} step={0.1} />
              <span className="calib-ref-unit">metres above road</span>
            </div>

            {/* Tilt angle */}
            <div className="calib-fov-row">
              <label className="calib-ref-label">Tilt angle (°)</label>
              <input type="number" className="calib-ref-input" style={{width:72}}
                value={tiltAngle} onChange={e => setTiltAngle(Number(e.target.value))}
                min={0} max={60} step={5} />
              <span className="calib-ref-unit">
                {tiltAngle === 0  ? '⬇️ Straight down' :
                 tiltAngle < 15  ? '🔷 Slight tilt' :
                 tiltAngle < 35  ? '📐 Normal mount (recommended)' :
                                   '⚠️ Large tilt — less accurate'}
              </span>
            </div>

            {/* Tilt visual guide */}
            <div className="calib-tilt-visual">
              <div className="calib-tilt-diagram">
                <div className="calib-tilt-phone" style={{ transform: `rotate(${tiltAngle}deg)` }}>📱</div>
                <div className="calib-tilt-road">――――― road ―――――</div>
              </div>
              <div className="calib-tilt-formula">
                <code>effective dist = {camHeight}m / cos({tiltAngle}°)
                  = {(camHeight / Math.cos(tiltAngle * Math.PI / 180)).toFixed(2)}m</code>
              </div>
            </div>

            {/* Common values hint */}
            <div className="calib-fov-hint">
              <p>💡 Common values:</p>
              <table style={{width:'100%', fontSize:'0.8rem', borderCollapse:'collapse'}}>
                <thead><tr style={{color:'#92400e'}}>
                  <th style={{textAlign:'left', padding:'2px 4px'}}>Setup</th>
                  <th style={{padding:'2px 4px'}}>Height</th>
                  <th style={{padding:'2px 4px'}}>FOV</th>
                  <th style={{padding:'2px 4px'}}>Tilt</th>
                </tr></thead>
                <tbody>
                  <tr><td style={{padding:'2px 4px'}}>Handheld walking</td><td style={{textAlign:'center'}}>1.2m</td><td style={{textAlign:'center'}}>75°</td><td style={{textAlign:'center'}}>15°</td></tr>
                  <tr><td style={{padding:'2px 4px'}}>Scooter handlebar</td><td style={{textAlign:'center'}}>1.0m</td><td style={{textAlign:'center'}}>65°</td><td style={{textAlign:'center'}}>20°</td></tr>
                  <tr><td style={{padding:'2px 4px'}}>Car dashboard</td><td style={{textAlign:'center'}}>0.9m</td><td style={{textAlign:'center'}}>65°</td><td style={{textAlign:'center'}}>25°</td></tr>
                  <tr><td style={{padding:'2px 4px'}}>Straight down</td><td style={{textAlign:'center'}}>1.0m</td><td style={{textAlign:'center'}}>70°</td><td style={{textAlign:'center'}}>0°</td></tr>
                </tbody>
              </table>
            </div>
          </div>

          {error && <p className="calib-error">{error}</p>}
          <div className="calib-btn-row">
            <button className="calib-btn calib-btn--secondary" onClick={() => setStep('method')}>← Back</button>
            <button className="calib-btn calib-btn--primary" onClick={handleFovConfirm}>
              ✓ Apply Settings
            </button>
          </div>
        </div>
      )}

      {/* ── Step: Capture (with live camera preview) ── */}
      {step === 'capture' && (
        <div className="calib-step calib-step--wide">
          <h2 className="calib-title">📐 Step 1 — Place A4 Paper & Capture</h2>
          <div className="calib-vehicle-tip">
            <strong>🛵 Vehicle users:</strong> Keep vehicle on flat ground (standing position).
            Place A4 paper flat on road directly in front of camera view.
            Paper should be fully visible on screen below.
          </div>

          {/* Live camera preview inside modal */}
          <div className="calib-live-preview">
            <video
              ref={combinedVideoRef}
              autoPlay playsInline muted
              className="calib-live-video"
            />
            <div className="calib-live-label">📷 Live Camera — A4 paper should appear here</div>
          </div>

          {error && <p className="calib-error">{error}</p>}
          <button className="calib-btn calib-btn--primary" onClick={captureFrame}>
            📸 Capture Frame
          </button>
        </div>
      )}

      {/* ── Step: Click corners ── */}
      {step === 'click' && capturedImg && (
        <div className="calib-step calib-step--wide">
          <h2 className="calib-title">
            Step 2 — Click 4 Corners of A4 Paper
            <span className="calib-progress"> ({points.length}/4)</span>
          </h2>

          {/* Visual guide showing corner order */}
          <div className="calib-corner-guide">
            <div className="calib-corner-diagram">
              <div className="calib-corner-dot" style={{top:0,left:0}}>
                <span className="calib-corner-num">1</span>
                <span className="calib-corner-name">TL</span>
              </div>
              <div className="calib-corner-dot" style={{top:0,right:0}}>
                <span className="calib-corner-num">2</span>
                <span className="calib-corner-name">TR</span>
              </div>
              <div className="calib-corner-dot" style={{bottom:0,right:0}}>
                <span className="calib-corner-num">3</span>
                <span className="calib-corner-name">BR</span>
              </div>
              <div className="calib-corner-dot" style={{bottom:0,left:0}}>
                <span className="calib-corner-num">4</span>
                <span className="calib-corner-name">BL</span>
              </div>
              <span className="calib-diagram-label">A4 Paper</span>
            </div>
            <p className="calib-corner-hint">
              Click corners <strong>as they appear on YOUR screen</strong> — portrait or landscape both work!
              The numbers show the order: 1→2→3→4
            </p>
          </div>

          <div
            className="calib-img-wrap"
            ref={overlayRef}
            onClick={handleImgClick}
            style={{ cursor: points.length < 4 ? 'crosshair' : 'default' }}
          >
            <img src={capturedImg} alt="Calibration frame" className="calib-img" draggable={false} />
            {points.map(([px, py], i) => (
              <div
                key={i}
                className="calib-point"
                style={{ left: `${(px / imgSize.w) * 100}%`, top: `${(py / imgSize.h) * 100}%` }}
              >
                <span className="calib-point-label">{LABELS[i]}</span>
              </div>
            ))}
          </div>

          <div className="calib-ref-row">
            <label className="calib-ref-label">Reference width:</label>
            <input
              type="number"
              className="calib-ref-input"
              value={refWidth}
              onChange={e => setRefWidth(Number(e.target.value))}
              min={10} max={2000}
            />
            <span className="calib-ref-unit">mm &nbsp;(A4 = 210 mm)</span>
          </div>

          {error && <p className="calib-error">{error}</p>}

          <div className="calib-btn-row">
            <button className="calib-btn calib-btn--secondary" onClick={() => { setPoints([]); setStep('capture'); }}>
              ↺ Recapture
            </button>
            <button
              className="calib-btn calib-btn--secondary"
              onClick={() => setPoints(p => p.slice(0, -1))}
              disabled={points.length === 0}
            >
              ← Undo
            </button>
            <button
              className="calib-btn calib-btn--primary"
              onClick={runCalibration}
              disabled={points.length < 4 || loading}
            >
              {loading ? 'Calibrating…' : '✓ Confirm'}
            </button>
          </div>
        </div>
      )}

      {/* ── Step: Done ── */}
      {step === 'done' && result && (
        <div className="calib-step">
          <div className="calib-icon">✅</div>
          <h2 className="calib-title">Calibration Complete!</h2>
          <div className="calib-result-box">
            <p><strong>mm / pixel:</strong> {result.mm_per_pixel.toFixed(5)}</p>
            {/* A4 Paper method */}
            {result.avg_px_width && (
              <>
                <p><strong>Paper width (pixels):</strong> {result.avg_px_width.toFixed(1)} px</p>
                <p><strong>Paper width (real):</strong> {result.real_width_mm} mm</p>
              </>
            )}
            {/* FOV Quick Setup method */}
            {result.method === 'fov' && (
              <>
                <p><strong>FOV:</strong> {result.fov}°</p>
                <p><strong>Height:</strong> {result.camHeight} m</p>
                <p><strong>Tilt:</strong> {result.tiltAngle}°</p>
                <p><strong>Effective distance:</strong> {(result.camHeight / Math.cos(result.tiltAngle * Math.PI / 180)).toFixed(2)} m</p>
              </>
            )}
          </div>
          <p className="calib-desc">Size measurements will now be accurate. You can start scanning!</p>
        </div>
      )}
    </div>
  );
}

// ---------------------------------------------------------------------------
// Main LiveCameraPage
// ---------------------------------------------------------------------------
export default function LiveCameraPage({ liveLocation }) {
  const videoRef     = useRef(null);
  const canvasRef    = useRef(null);
  const streamRef    = useRef(null);
  const loopRef      = useRef(null);
  const busyRef      = useRef(false);
  const audioCtxRef  = useRef(null);
  const lastAlertRef = useRef(0);

  const [isRunning,  setIsRunning]  = useState(false);
  const [detections, setDetections] = useState([]);
  const [videoSize,  setVideoSize]  = useState({ w: 0, h: 0 });
  const [fps,        setFps]        = useState(2);
  const [totalFound, setTotalFound] = useState(0);
  const [apiError,   setApiError]   = useState('');
  const [mapMarkers, setMapMarkers]   = useState([]);
  const [camError,   setCamError]     = useState('');
  const [inferMs,    setInferMs]      = useState(null);
  const [camReady,   setCamReady]     = useState(false);

  // Consecutive-frame pothole confirmation counter
  const confirmCountRef = useRef(0);

  // Calibration
  const [mmPerPixel, setMmPerPixel] = useState(null);
  const [showCalib,  setShowCalib]  = useState(false);

  // ── Camera start/stop ─────────────────────────────────────────────────────
  const startCamera = useCallback(async () => {
    setCamError('');
    if (!navigator.mediaDevices?.getUserMedia) {
      setCamError('Camera not available — open with https:// and accept the certificate.');
      return;
    }
    try {
      const stream = await navigator.mediaDevices.getUserMedia({
        video: { facingMode: { ideal: 'environment' }, width: { ideal: 1280 }, height: { ideal: 720 } },
        audio: false,
      });
      streamRef.current = stream;
      if (videoRef.current) videoRef.current.srcObject = stream;
    } catch (err) {
      if (err.name !== 'AbortError') setCamError(`Camera error: ${err.message}`);
    }
  }, []);

  const stopCamera = useCallback(() => {
    streamRef.current?.getTracks().forEach(t => t.stop());
    streamRef.current = null;
    if (videoRef.current) videoRef.current.srcObject = null;
    setCamReady(false);
  }, []);

  // ── Inference ─────────────────────────────────────────────────────────────
  const captureAndPredict = useCallback(async () => {
    if (busyRef.current) return;
    const video  = videoRef.current;
    const canvas = canvasRef.current;
    if (!video || !canvas || video.readyState < 2) return;

    const vw = video.videoWidth;
    const vh = video.videoHeight;
    if (!vw || !vh) return;

    canvas.width  = vw;
    canvas.height = vh;
    setVideoSize({ w: vw, h: vh });
    canvas.getContext('2d').drawImage(video, 0, 0, vw, vh);

    canvas.toBlob(async (blob) => {
      if (!blob) return;
      busyRef.current = true;
      const t0 = performance.now();
      try {
        const form = new FormData();
        form.append('file', blob, 'frame.jpg');
        const mpp = mmPerPixel ?? 0;
        const res = await fetch(`${PREDICTION_API_URL}?mm_per_pixel=${mpp}`, { method: 'POST', body: form });
        if (!res.ok) throw new Error(`HTTP ${res.status}`);

        const data = await res.json();
        setInferMs(Math.round(performance.now() - t0));
        setApiError('');

        if (data.success) {
          // Accept both potholes AND obstacles
          const dets = data.detections ?? [];
          setDetections(dets);

          const potholes = dets.filter(d => d.detection_type === 'pothole' || (!d.detection_type && (String(d?.label ?? '').toLowerCase() === 'pothole' || d?.class_id === 0)));
          setTotalFound(prev => prev + dets.length);

          const hasCritical = potholes.some(d => d.severity === 'critical');
          const now = Date.now();
          if (hasCritical && now - lastAlertRef.current > 3000) {
            lastAlertRef.current = now;
            if (!audioCtxRef.current) audioCtxRef.current = new AudioContext();
            playAlertBeep(audioCtxRef.current);
          }

          if (potholes.length > 0) {
            confirmCountRef.current += 1;
          } else {
            confirmCountRef.current = 0;
          }

          // Add pothole markers after MIN_CONFIRM_FRAMES
          if (potholes.length > 0 && liveLocation && confirmCountRef.current >= MIN_CONFIRM_FRAMES) {
            const anchor = { lat: liveLocation.latitude, lng: liveLocation.longitude };
            setMapMarkers(prev => {
              const newOnes = potholes
                .map((d, i) => ({
                  id:             `ph-${Date.now()}-${i}`,
                  lat:            anchor.lat,
                  lng:            anchor.lng,
                  detection_type: 'pothole',
                  severity:       d.severity ?? 'low',
                  confidence:     Number(d.confidence ?? 0),
                  width_cm:       d.width_cm,
                  height_cm:      d.height_cm,
                }))
                .filter(nm =>
                  !prev.some(existing =>
                    haversineM(existing.lat, existing.lng, nm.lat, nm.lng) < MIN_MARKER_DISTANCE_M
                  )
                );
              return [...prev.slice(-100), ...newOnes];
            });
          }

          // Add obstacle markers immediately (no confirmation needed)
          const obstacles = dets.filter(d => d.detection_type === 'obstacle');
          if (obstacles.length > 0 && liveLocation) {
            const anchor = { lat: liveLocation.latitude, lng: liveLocation.longitude };
            setMapMarkers(prev => {
              const newOnes = obstacles
                .map((d, i) => ({
                  id:             `obs-${Date.now()}-${i}`,
                  lat:            anchor.lat,
                  lng:            anchor.lng,
                  detection_type: 'obstacle',
                  label:          d.label ?? 'obstacle',
                  severity:       null,
                  confidence:     Number(d.confidence ?? 0),
                  width_cm:       d.width_cm,
                  height_cm:      d.height_cm,
                }))
                .filter(nm =>
                  !prev.some(existing =>
                    haversineM(existing.lat, existing.lng, nm.lat, nm.lng) < MIN_MARKER_DISTANCE_M
                  )
                );
              return [...prev.slice(-100), ...newOnes];
            });
          }
        }
      } catch (err) {
        setApiError(err.message);
      } finally {
        busyRef.current = false;
      }
    }, 'image/jpeg', 0.82);
  }, [liveLocation, mmPerPixel]);

  useEffect(() => {
    if (!isRunning) { clearInterval(loopRef.current); return; }
    loopRef.current = setInterval(captureAndPredict, Math.round(1000 / fps));
    return () => clearInterval(loopRef.current);
  }, [isRunning, fps, captureAndPredict]);

  useEffect(() => {
    startCamera();
    return () => { stopCamera(); clearInterval(loopRef.current); };
  }, [startCamera, stopCamera]);

  function handleToggle() {
    if (!camReady || !mmPerPixel) return;
    setIsRunning(prev => !prev);
    if (isRunning) setDetections([]);
  }

  function handleClear() {
    setMapMarkers([]); setTotalFound(0); setDetections([]); setApiError('');
  }

  // Build bbox overlays for ALL detections (pothole + obstacle)
  const bboxOverlays = (videoSize.w > 0 && videoSize.h > 0)
    ? detections.map((det, idx) => {
        if (!Array.isArray(det.bbox_xyxy) || det.bbox_xyxy.length !== 4) return null;
        const [x1, y1, x2, y2] = det.bbox_xyxy.map(Number);
        const cfg = getDetectionConfig(det);
        const typeEmoji = det.detection_type === 'obstacle' ? '🚧' : '🕳️';
        return {
          id:     `bbox-${idx}`,
          left:   (x1 / videoSize.w) * 100,
          top:    (y1 / videoSize.h) * 100,
          width:  ((x2 - x1) / videoSize.w) * 100,
          height: ((y2 - y1) / videoSize.h) * 100,
          label:  `${typeEmoji} ${cfg.label} · ${Number(det.confidence ?? 0).toFixed(2)}`,
          dist:   det.estimated_distance_m,
          size:   det.width_cm && det.height_cm ? `${det.width_cm}×${det.height_cm}cm` : null,
          cfg,
          isObstacle: det.detection_type === 'obstacle',
        };
      }).filter(Boolean)
    : [];

  return (
    <section className="view-shell">
      {/* ── Header ── */}
      <header className="cam-header">
        <div className="cam-header-left">
          <p className="eyebrow">Live camera mode</p>
          <h1 className="cam-title">Real-Time Road Detector</h1>
          <p className="cam-subtitle">Detects potholes 🕳️ and obstacles 🚧 (cone, barrel, barrier) in real time.</p>
        </div>
        <div className="cam-stats-cluster">
          <div className="cam-stat-pill">
            <span className="cam-stat-value">{totalFound}</span>
            <span className="cam-stat-label">detected</span>
          </div>
          <div className="cam-stat-pill">
            <span className="cam-stat-value">{detections.length}</span>
            <span className="cam-stat-label">in frame</span>
          </div>
          {inferMs !== null && (
            <div className="cam-stat-pill">
              <span className="cam-stat-value">{inferMs} ms</span>
              <span className="cam-stat-label">inference</span>
            </div>
          )}
          <div
            className={`cam-stat-pill ${mmPerPixel ? 'cam-stat-pill--calibrated' : 'cam-stat-pill--uncalibrated'}`}
            style={{ cursor: 'pointer' }}
            onClick={() => setShowCalib(true)}
          >
            <span className="cam-stat-value">{mmPerPixel ? '✓ CAL' : '⚠ CAL'}</span>
            <span className="cam-stat-label">{mmPerPixel ? `${mmPerPixel.toFixed(3)} mm/px` : 'tap to calibrate'}</span>
          </div>
        </div>
      </header>

      {/* ── Camera error ── */}
      {camError && (
        <div className="cam-error-banner">
          ⚠️ {camError}
        </div>
      )}

      {/* ── Calibration required banner ── */}
      {!mmPerPixel && (
        <div className="calib-required-banner">
          📐 <strong>Camera calibration required</strong> before you can start scanning.&nbsp;
          <button className="calib-inline-btn" onClick={() => setShowCalib(true)}>
            Calibrate Now →
          </button>
        </div>
      )}

      {/* ── Video viewport ── */}
      <div className="cam-viewport-wrap">
        {isRunning && <div className="cam-scan-ring" aria-hidden="true" />}
        <video
          ref={videoRef}
          className="cam-video"
          autoPlay playsInline muted
          onCanPlay={() => setCamReady(true)}
          onError={e => setCamError(`Video error: ${e.message}`)}
        />
        <canvas ref={canvasRef} style={{ display: 'none' }} />
        {bboxOverlays.map(box => (
          <div
            key={box.id}
            className="cam-bbox"
            style={{
              left: `${box.left}%`, top: `${box.top}%`,
              width: `${box.width}%`, height: `${box.height}%`,
              borderColor: box.cfg.color,
              background: `${box.cfg.color}18`,
              boxShadow: `0 0 0 1px ${box.cfg.color}55, inset 0 0 0 1px ${box.cfg.color}33`,
            }}
          >
            <span className="cam-bbox-label" style={{ background: box.cfg.color }}>{box.label}</span>
            {(box.dist || box.size) && (
              <span className="cam-bbox-meta" style={{ background: box.cfg.color }}>
                {box.dist ? `~${box.dist} m` : ''}{box.dist && box.size ? ' · ' : ''}{box.size ?? ''}
              </span>
            )}
          </div>
        ))}
        <div className={`cam-status-chip ${isRunning ? 'cam-status-chip--live' : 'cam-status-chip--idle'}`}>
          {isRunning ? '● SCANNING' : '○ PAUSED'}
        </div>
        {apiError && <div className="cam-api-toast">⚡ {apiError}</div>}
      </div>

      {/* ── Controls ── */}
      <div className="cam-controls">
        <button
          id="cam-toggle-btn"
          type="button"
          className={`cam-btn ${isRunning ? 'cam-btn--stop' : 'cam-btn--start'}`}
          onClick={handleToggle}
          disabled={!camReady || !mmPerPixel}
          title={!mmPerPixel ? 'Complete calibration first' : ''}
        >
          {!mmPerPixel ? '🔒 Calibrate First' : isRunning ? '⏹ Stop Scanning' : '▶ Start Scanning'}
        </button>

        <div className="cam-fps-control">
          <label htmlFor="cam-fps-slider" className="cam-fps-label">
            Speed: <strong>{fps} fps</strong>
          </label>
          <input
            id="cam-fps-slider"
            type="range" min={1} max={5} step={1}
            value={fps} onChange={e => setFps(Number(e.target.value))}
            className="cam-fps-slider" disabled={isRunning}
          />
          <div className="cam-fps-ticks">
            <span>1</span><span>2</span><span>3</span><span>4</span><span>5</span>
          </div>
        </div>

        <button type="button" className="cam-btn cam-btn--calib" onClick={() => setShowCalib(true)}>
          📐 {mmPerPixel ? 'Re-Calibrate' : 'Calibrate'}
        </button>

        <button id="cam-clear-btn" type="button" className="cam-btn cam-btn--clear" onClick={handleClear}>
          🗑 Clear
        </button>
      </div>

      {/* ── Calibration modal ── */}
      {showCalib && (
        <div
          className="calib-modal-overlay"
          onClick={e => { if (e.target === e.currentTarget && mmPerPixel) setShowCalib(false); }}
        >
          <div className="calib-modal">
            <div className="calib-modal-header">
              <h2>📐 Camera Calibration</h2>
              {mmPerPixel && (
                <button className="calib-modal-close" onClick={() => setShowCalib(false)}>✕</button>
              )}
            </div>
            <CalibrationWizard
              stream={streamRef.current}
              onCalibrated={mpp => {
                setMmPerPixel(mpp);
                setTimeout(() => setShowCalib(false), 1800);
              }}
            />
          </div>
        </div>
      )}

      {/* ── Detection cards ── */}
      {detections.length > 0 && (
        <div className="cam-detection-grid">
          {detections.map((det, i) => {
            const cfg = getDetectionConfig(det);
            const isObstacle = det.detection_type === 'obstacle';
            return (
              <article key={i} className="cam-det-card" style={{ borderColor: cfg.border, background: cfg.bg }}>
                <div className="cam-det-card-top">
                  <span className="cam-det-number" style={{ color: cfg.color }}>#{i + 1}</span>
                  <span className="cam-det-badge" style={{ background: cfg.color, color: '#fff' }}>
                    {isObstacle ? '🚧' : '🕳️'} {cfg.label}
                  </span>
                  <span className="cam-det-conf">{Number(det.confidence ?? 0).toFixed(2)} conf</span>
                  {det.calibrated && <span className="cam-det-calib-badge">📐 calibrated</span>}
                  {isObstacle && <span className="cam-det-calib-badge" style={{background:'#f97316',color:'#fff'}}>obstacle</span>}
                </div>
                <div className="cam-det-card-body">
                  {det.width_cm && <p>📐 {det.width_cm} × {det.height_cm} cm</p>}
                  {det.area_cm2 && <p>📏 {det.area_cm2} cm²</p>}
                  {det.estimated_distance_m && <p>📍 ~{det.estimated_distance_m} m away</p>}
                </div>
              </article>
            );
          })}
        </div>
      )}

      {/* ── GPS map ── */}
      <div className="cam-map-section">
        <div className="cam-map-header">
          <p className="panel-label">Live detection map</p>
          <span className="cam-gps-pill">
            {liveLocation
              ? `📍 ${liveLocation.latitude.toFixed(4)}, ${liveLocation.longitude.toFixed(4)}`
              : '⚠️ GPS not available'}
          </span>
          <span className="cam-marker-count">{mapMarkers.length} markers</span>
        </div>
        <MiniMap
          markers={mapMarkers}
          liveLocation={liveLocation}
          onRemoveMarker={(id) => setMapMarkers(prev => prev.filter(m => m.id !== id))}
        />
      </div>
    </section>
  );
}
