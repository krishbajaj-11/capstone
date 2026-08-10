import { useCallback, useEffect, useMemo, useRef, useState } from 'react';
import LiveCameraPage from './LiveCameraPage';
import { CircleMarker, MapContainer, Marker, Popup, TileLayer, useMap } from 'react-leaflet';
import L from 'leaflet';
import 'leaflet/dist/leaflet.css';

const FALLBACK_CENTER = [30.3398, 76.3869]; // Patiala – used only if geolocation is unavailable
const MAX_RENDER_POINTS = 8000;
const PREDICTION_API_URL = '/predict';
const CLUSTER_COLORS = [
  '#c2410c',
  '#1d4ed8',
  '#15803d',
  '#7c3aed',
  '#be123c',
  '#0369a1',
  '#a16207',
  '#0f766e',
  '#b91c1c',
  '#4338ca'
];

// ---------------------------------------------------------------------------
// Geolocation hook – continuously watches the device position
// ---------------------------------------------------------------------------
function useGeolocation() {
  const [location, setLocation] = useState(null);   // { latitude, longitude, accuracy }
  const [geoError, setGeoError] = useState('');
  const [geoStatus, setGeoStatus] = useState('idle'); // idle | requesting | live | error
  const watchIdRef = useRef(null);

  const start = useCallback(() => {
    if (!navigator.geolocation) {
      setGeoError('Geolocation is not supported by your browser.');
      setGeoStatus('error');
      return;
    }

    setGeoStatus('requesting');
    setGeoError('');

    watchIdRef.current = navigator.geolocation.watchPosition(
      (pos) => {
        setLocation({
          latitude: pos.coords.latitude,
          longitude: pos.coords.longitude,
          accuracy: pos.coords.accuracy
        });
        setGeoStatus('live');
      },
      (err) => {
        setGeoError(err.message);
        setGeoStatus('error');
      },
      { enableHighAccuracy: true, timeout: 15000, maximumAge: 5000 }
    );
  }, []);

  const stop = useCallback(() => {
    if (watchIdRef.current !== null) {
      navigator.geolocation.clearWatch(watchIdRef.current);
      watchIdRef.current = null;
    }
    setGeoStatus('idle');
  }, []);

  // Auto-start on mount
  useEffect(() => {
    start();
    return () => {
      if (watchIdRef.current !== null) {
        navigator.geolocation.clearWatch(watchIdRef.current);
      }
    };
  }, [start]);

  const center = location
    ? [location.latitude, location.longitude]
    : FALLBACK_CENTER;

  return { location, center, geoError, geoStatus, start, stop };
}

// ---------------------------------------------------------------------------
// Helpers
// ---------------------------------------------------------------------------
function parseDataset(rawText) {
  return rawText
    .split('\n')
    .map((line) => line.trim())
    .filter(Boolean)
    .map((line, index) => {
      const [lonString, latString] = line.split(/[\s,]+/);
      const longitude = Number(lonString);
      const latitude = Number(latString);

      if (!Number.isFinite(latitude) || !Number.isFinite(longitude)) {
        return null;
      }

      return {
        id: `${index}-${latitude}-${longitude}`,
        latitude,
        longitude
      };
    })
    .filter(Boolean);
}

function parseClusterCsv(rawText) {
  const rows = rawText
    .split('\n')
    .map((line) => line.trim())
    .filter(Boolean);

  if (rows.length === 0) {
    return [];
  }

  const hasHeader = rows[0].toLowerCase().includes('cluster');
  const dataRows = hasHeader ? rows.slice(1) : rows;

  return dataRows
    .map((line, index) => {
      const [lonString, latString, clusterString] = line.split(',').map((item) => item.trim());
      const longitude = Number(lonString);
      const latitude = Number(latString);
      const cluster = Number(clusterString);

      if (!Number.isFinite(longitude) || !Number.isFinite(latitude) || !Number.isFinite(cluster)) {
        return null;
      }

      return {
        id: `${index}-${latitude}-${longitude}-${cluster}`,
        latitude,
        longitude,
        cluster
      };
    })
    .filter(Boolean);
}

function colorForCluster(cluster) {
  if (cluster === 0) {
    return '#6b7280';
  }

  return CLUSTER_COLORS[(cluster - 1) % CLUSTER_COLORS.length];
}

function samplePoints(points, maxPoints) {
  if (points.length <= maxPoints) {
    return points;
  }

  const step = Math.ceil(points.length / maxPoints);
  const sampled = [];
  for (let i = 0; i < points.length; i += step) {
    sampled.push(points[i]);
  }
  return sampled.slice(0, maxPoints);
}

function metersToLatitudeDegrees(meters) {
  return meters / 111320;
}

function metersToLongitudeDegrees(meters, latitude) {
  const latitudeRadians = (latitude * Math.PI) / 180;
  const metersPerDegree = 111320 * Math.cos(latitudeRadians);

  if (metersPerDegree === 0) {
    return 0;
  }

  return meters / metersPerDegree;
}

function randomNearbyCoordinate(anchor, maxDistanceMeters = 5) {
  const anchorLatitude = Array.isArray(anchor) ? anchor[0] : anchor.latitude;
  const anchorLongitude = Array.isArray(anchor) ? anchor[1] : anchor.longitude;
  const radiusMeters = Math.sqrt(Math.random()) * maxDistanceMeters;
  const angle = Math.random() * Math.PI * 2;
  const latitudeOffset = metersToLatitudeDegrees(radiusMeters * Math.sin(angle));
  const longitudeOffset = metersToLongitudeDegrees(radiusMeters * Math.cos(angle), anchorLatitude);

  return {
    latitude: anchorLatitude + latitudeOffset,
    longitude: anchorLongitude + longitudeOffset
  };
}

// Extract ALL detections (potholes + obstacles)
function extractAllDetections(apiResponse) {
  if (!apiResponse || !Array.isArray(apiResponse.detections)) {
    return [];
  }
  return apiResponse.detections;
}

// Legacy: pothole-only extraction (still used for GPS marker scattering)
function extractPotholeDetections(apiResponse) {
  if (!apiResponse || !Array.isArray(apiResponse.detections)) {
    return [];
  }
  return apiResponse.detections.filter((detection) => {
    const label = String(detection?.label ?? '').toLowerCase();
    return detection?.detection_type === 'pothole' || label === 'pothole' || detection?.class_id === 0;
  });
}

// Detection color map
const OBSTACLE_COLORS = {
  cone:    { fill: '#f59e0b', border: '#d97706' },
  barrel:  { fill: '#8b5cf6', border: '#7c3aed' },
  barrier: { fill: '#f97316', border: '#ea580c' },
};

const WATERLOGGING_SEVERITY_COLORS = {
  low:      { fill: '#38bdf8', border: '#0284c7' },
  moderate: { fill: '#0ea5e9', border: '#0369a1' },
  high:     { fill: '#0369a1', border: '#075985' },
  critical: { fill: '#1e3a5f', border: '#0f2340' },
};

function getDetectionColor(det) {
  if (det.detection_type === 'obstacle') {
    return OBSTACLE_COLORS[det.label] ?? { fill: '#f97316', border: '#ea580c' };
  }
  if (det.detection_type === 'waterlogging') {
    return WATERLOGGING_SEVERITY_COLORS[det.severity] ?? { fill: '#38bdf8', border: '#0284c7' };
  }
  // pothole
  const SEVERITY_FILL = { low: '#22c55e', moderate: '#f59e0b', high: '#f97316', critical: '#ef4444' };
  const fill = SEVERITY_FILL[det.severity] ?? '#ef4444';
  return { fill, border: fill };
}

function detectionEmoji(det) {
  if (det.detection_type === 'obstacle') return '🚧';
  if (det.detection_type === 'waterlogging') return '💧';
  return '🕳';
}

function detectionDisplayLabel(det) {
  if (det.detection_type === 'obstacle') return det.label?.charAt(0).toUpperCase() + det.label?.slice(1);
  if (det.detection_type === 'waterlogging') return det.label?.charAt(0).toUpperCase() + det.label?.slice(1) || 'Waterlogging';
  return 'Pothole';
}

function buildDetectionMarkers(apiResponse, liveLocation) {
  // Anchor cluster around user's real GPS position (or fallback)
  const anchor = liveLocation
    ? { latitude: liveLocation.latitude, longitude: liveLocation.longitude }
    : { latitude: FALLBACK_CENTER[0], longitude: FALLBACK_CENTER[1] };

  return extractAllDetections(apiResponse).map((detection, index) => {
    const location = randomNearbyCoordinate(anchor, 10);
    return {
      id: `${index}-${detection.label ?? 'det'}-${location.latitude}-${location.longitude}`,
      ...location,
      detection
    };
  });
}

// Keep legacy for backward compat
function buildPotholeMarkers(apiResponse, liveLocation) {
  const anchor = liveLocation
    ? { latitude: liveLocation.latitude, longitude: liveLocation.longitude }
    : { latitude: FALLBACK_CENTER[0], longitude: FALLBACK_CENTER[1] };

  return extractPotholeDetections(apiResponse).map((detection, index) => {
    const location = randomNearbyCoordinate(anchor, 10);
    return {
      id: `${index}-${detection.class_id ?? 'pothole'}-${location.latitude}-${location.longitude}`,
      ...location,
      detection
    };
  });
}

// ---------------------------------------------------------------------------
// Risk clustering utilities
// ---------------------------------------------------------------------------

const RISK_META = {
  high:   { bg: '#ef4444', ring: '#dc2626', glow: '#ef444455', label: 'HIGH RISK'   },
  medium: { bg: '#f97316', ring: '#ea580c', glow: '#f9731655', label: 'MEDIUM RISK' },
  low:    { bg: '#22c55e', ring: '#16a34a', glow: '#22c55e55', label: 'LOW RISK'    },
};

function computeClusterRisk(detections) {
  const types      = detections.map(d => d.detection_type);
  const severities = detections.map(d => d.severity);
  const hasWL       = types.includes('waterlogging');
  const hasCritical = severities.includes('critical');
  const hasHigh     = severities.includes('high');
  const count       = detections.length;
  if (hasCritical || (hasWL && hasHigh) || count >= 3) return 'high';
  if (hasWL || hasHigh || count >= 2)                   return 'medium';
  return 'low';
}

/** Haversine distance in metres between two [lat, lng] pairs. */
function haversineM([lat1, lon1], [lat2, lon2]) {
  const R    = 6_371_000;
  const dLat = (lat2 - lat1) * Math.PI / 180;
  const dLon = (lon2 - lon1) * Math.PI / 180;
  const a    = Math.sin(dLat / 2) ** 2
    + Math.cos(lat1 * Math.PI / 180) * Math.cos(lat2 * Math.PI / 180)
    * Math.sin(dLon / 2) ** 2;
  return R * 2 * Math.atan2(Math.sqrt(a), Math.sqrt(1 - a));
}

/** Greedy radius-based clustering of map markers. */
function clusterByRadius(markers, radiusM) {
  const used     = new Array(markers.length).fill(false);
  const clusters = [];
  for (let i = 0; i < markers.length; i++) {
    if (used[i]) continue;
    const group = [i];
    used[i] = true;
    for (let j = i + 1; j < markers.length; j++) {
      if (used[j]) continue;
      const d = haversineM(
        [markers[i].latitude, markers[i].longitude],
        [markers[j].latitude, markers[j].longitude],
      );
      if (d <= radiusM) { group.push(j); used[j] = true; }
    }
    const lat  = group.reduce((s, k) => s + markers[k].latitude,  0) / group.length;
    const lng  = group.reduce((s, k) => s + markers[k].longitude, 0) / group.length;
    const dets = group.map(k => markers[k].detection);
    const risk = computeClusterRisk(dets);
    clusters.push({ lat, lng, detections: dets, risk, count: group.length });
  }
  return clusters;
}

/** Build a Leaflet DivIcon for a risk cluster bubble. */
function createRiskIcon(cluster) {
  const { bg, ring, glow, label } = RISK_META[cluster.risk];
  const sz   = cluster.count >= 3 ? 54 : cluster.count === 2 ? 46 : 38;
  const html = `
    <div style="position:relative;width:${sz}px;height:${sz}px">
      <div style="
        position:absolute;inset:-6px;
        border-radius:50%;
        background:${glow};
        animation:riskPulse 2.2s ease-out infinite;
      "></div>
      <div style="
        position:absolute;inset:0;
        background:${bg};
        border:2.5px solid ${ring};
        border-radius:50%;
        display:flex;flex-direction:column;
        align-items:center;justify-content:center;
        color:#fff;font-family:system-ui,sans-serif;
        box-shadow:0 2px 10px ${bg}88,0 0 0 3px ${glow};
      ">
        <span style="font-size:${cluster.count > 1 ? 15 : 13}px;font-weight:800;line-height:1">${cluster.count}</span>
        <span style="font-size:7.5px;font-weight:700;letter-spacing:0.04em;margin-top:1px">${label.split(' ')[0]}</span>
      </div>
    </div>`;
  return L.divIcon({ html, className: 'risk-cluster-icon', iconSize: [sz, sz], iconAnchor: [sz / 2, sz / 2] });
}

// ---------------------------------------------------------------------------
// Map utility components
// ---------------------------------------------------------------------------

/** Fits the map view to a set of lat/lng bounds. */
function FitToPoints({ bounds }) {
  const map = useMap();

  useEffect(() => {
    if (!bounds || bounds.length === 0) {
      return;
    }

    map.fitBounds(bounds, { padding: [24, 24] });
  }, [map, bounds]);

  return null;
}

/** Smoothly flies the map to a new center+zoom when `center` changes. */
function RecenterOnLocation({ center, zoom = 16 }) {
  const map = useMap();
  const prevCenterRef = useRef(null);

  useEffect(() => {
    if (!center) return;
    const [lat, lng] = center;
    const prev = prevCenterRef.current;
    // Only fly if the position changed meaningfully (>0.0001 deg ≈ 11 m)
    if (!prev || Math.abs(prev[0] - lat) > 0.0001 || Math.abs(prev[1] - lng) > 0.0001) {
      map.flyTo(center, zoom, { duration: 1.2 });
      prevCenterRef.current = center;
    }
  }, [map, center, zoom]);

  return null;
}

/** A blue pulsing dot that marks the user's live GPS position. */
function LiveLocationMarker({ location }) {
  if (!location) return null;

  return (
    <CircleMarker
      center={[location.latitude, location.longitude]}
      radius={8}
      pathOptions={{
        color: '#2563eb',
        fillColor: '#3b82f6',
        fillOpacity: 0.9,
        weight: 3
      }}
    >
      <Popup>
        <strong>📍 You are here</strong>
        <br />
        Lat: {location.latitude.toFixed(6)}
        <br />
        Lon: {location.longitude.toFixed(6)}
        <br />
        Accuracy: ±{Math.round(location.accuracy ?? 0)} m
      </Popup>
    </CircleMarker>
  );
}

/** Button inside the map that recenters on live location. */
function LocateMeControl({ location }) {
  const map = useMap();

  function handleLocate() {
    if (location) {
      map.flyTo([location.latitude, location.longitude], 17, { duration: 1.2 });
    }
  }

  return (
    <div className="locate-control leaflet-top leaflet-right" style={{ marginTop: 10, marginRight: 10 }}>
      <button
        type="button"
        className="locate-btn"
        onClick={handleLocate}
        title="Fly to my location"
        disabled={!location}
      >
        📍 Locate Me
      </button>
    </div>
  );
}

// ---------------------------------------------------------------------------
// Detection map — clusters nearby hazards into single risk markers
// ---------------------------------------------------------------------------
function DetectionMap({ markers, liveLocation, clusterRadiusM = 15 }) {
  const mapCenter = liveLocation
    ? [liveLocation.latitude, liveLocation.longitude]
    : FALLBACK_CENTER;

  const clusters = useMemo(
    () => clusterByRadius(markers, clusterRadiusM),
    [markers, clusterRadiusM],
  );

  const bounds = useMemo(() => {
    if (clusters.length === 0) return null;
    return clusters.map(c => [c.lat, c.lng]);
  }, [clusters]);

  return (
    <div className="map-wrap">
      <MapContainer center={mapCenter} zoom={16} scrollWheelZoom className="map">
        <TileLayer
          attribution='&copy; <a href="https://www.openstreetmap.org/copyright">OpenStreetMap</a> contributors'
          url="https://{s}.tile.openstreetmap.org/{z}/{x}/{y}.png"
        />

        <RecenterOnLocation center={mapCenter} zoom={16} />
        <LiveLocationMarker location={liveLocation} />
        <LocateMeControl location={liveLocation} />
        {bounds ? <FitToPoints bounds={bounds} /> : null}

        {clusters.map((cluster, ci) => {
          const icon   = createRiskIcon(cluster);
          const { label, bg, ring } = RISK_META[cluster.risk];
          return (
            <Marker
              key={`cluster-${ci}-${cluster.lat.toFixed(6)}-${cluster.lng.toFixed(6)}`}
              position={[cluster.lat, cluster.lng]}
              icon={icon}
            >
              <Popup minWidth={200}>
                <div style={{ fontFamily: 'system-ui,sans-serif' }}>
                  <div style={{
                    background: bg, color: '#fff', borderRadius: 6,
                    padding: '4px 10px', marginBottom: 6, fontWeight: 700,
                    fontSize: '0.85rem', letterSpacing: '0.04em'
                  }}>
                    ⚠️ {label} · {cluster.count} hazard{cluster.count > 1 ? 's' : ''}
                  </div>
                  {cluster.detections.map((det, di) => (
                    <div key={di} style={{
                      display: 'flex', alignItems: 'center', gap: 6,
                      padding: '3px 0', borderBottom: `1px solid #f1f5f9`,
                      fontSize: '0.82rem'
                    }}>
                      <span>{detectionEmoji(det)}</span>
                      <span style={{ fontWeight: 600 }}>{detectionDisplayLabel(det)}</span>
                      {det.severity && (
                        <span style={{
                          marginLeft: 'auto', fontSize: '0.72rem', fontWeight: 600,
                          padding: '1px 6px', borderRadius: 10,
                          background: getDetectionColor(det).fill + '33',
                          color: getDetectionColor(det).border
                        }}>{det.severity}</span>
                      )}
                    </div>
                  ))}
                  <div style={{ marginTop: 6, fontSize: '0.75rem', color: '#64748b' }}>
                    📍 {cluster.lat.toFixed(6)}, {cluster.lng.toFixed(6)}
                  </div>
                </div>
              </Popup>
            </Marker>
          );
        })}
      </MapContainer>
    </div>
  );
}

// ---------------------------------------------------------------------------
// DBSCAN page
// ---------------------------------------------------------------------------
function DbscanPage({ liveLocation }) {
  const [points, setPoints] = useState([]);
  const [sourceLabel, setSourceLabel] = useState('dataset.txt');
  const [error, setError] = useState('');
  const [isLoading, setIsLoading] = useState(false);

  async function loadPoints() {
    setIsLoading(true);
    setError('');

    try {
      const dbscanResponse = await fetch('/api/dbscan-points', { cache: 'no-store' });
      if (dbscanResponse.ok) {
        const rawCsv = await dbscanResponse.text();
        const parsedCsv = parseClusterCsv(rawCsv);
        if (parsedCsv.length > 0) {
          const dbscanFile = dbscanResponse.headers.get('X-Dbscan-File') || 'dbscan output';
          setSourceLabel(dbscanFile);
          setPoints(parsedCsv);
          return;
        }
      }

      const datasetResponse = await fetch('/dataset.txt', { cache: 'no-store' });
      if (!datasetResponse.ok) {
        throw new Error(`Dataset request failed: ${datasetResponse.status}`);
      }

      const rawText = await datasetResponse.text();
      const parsed = parseDataset(rawText).map((point) => ({ ...point, cluster: null }));
      setSourceLabel('dataset.txt');
      setPoints(parsed);
    } catch (err) {
      setError(err instanceof Error ? err.message : 'Failed to load points');
    } finally {
      setIsLoading(false);
    }
  }

  useEffect(() => {
    loadPoints();
  }, []);

  const clusterCount = useMemo(() => {
    const clusters = new Set(points.map((point) => point.cluster).filter((value) => Number.isInteger(value) && value > 0));
    return clusters.size;
  }, [points]);

  const noiseCount = useMemo(() => {
    return points.filter((point) => point.cluster === 0).length;
  }, [points]);

  const renderPoints = useMemo(() => samplePoints(points, MAX_RENDER_POINTS), [points]);
  const isSampled = points.length > renderPoints.length;

  const renderBounds = useMemo(() => {
    if (renderPoints.length === 0) {
      return null;
    }

    return renderPoints.map((point) => [point.latitude, point.longitude]);
  }, [renderPoints]);

  const mapCenter = liveLocation
    ? [liveLocation.latitude, liveLocation.longitude]
    : FALLBACK_CENTER;

  return (
    <section className="view-shell">
      <header className="hero-card">
        <p className="eyebrow">Existing dataset view</p>
        <h1>Patiala Pothole Map</h1>
        <p>Visualizes potholes and DBSCAN clusters from the latest output in ../out</p>
        <div className="stats-row">
          <p>Total points: {points.length}</p>
          <p>Rendered: {renderPoints.length}</p>
          <p>Clusters: {clusterCount}</p>
          <p>Noise: {noiseCount}</p>
          <p>Source: {sourceLabel}</p>
        </div>
        {isSampled ? (
          <p className="warn">Showing sampled points for performance. Full set has {points.length} points.</p>
        ) : null}
        <div className="controls-row">
          <button type="button" onClick={loadPoints} disabled={isLoading}>
            {isLoading ? 'Refreshing...' : 'Refresh After Running DBSCAN'}
          </button>
        </div>
        {error ? <p className="error">{error}</p> : null}
      </header>

      <main className="map-panel">
        <MapContainer center={mapCenter} zoom={13} scrollWheelZoom preferCanvas className="map">
          <TileLayer
            attribution='&copy; <a href="https://www.openstreetmap.org/copyright">OpenStreetMap</a> contributors'
            url="https://{s}.tile.openstreetmap.org/{z}/{x}/{y}.png"
          />

          <LiveLocationMarker location={liveLocation} />
          <LocateMeControl location={liveLocation} />

          {/* Only fit to data bounds – never override with GPS center when data is loaded */}
          {renderBounds ? <FitToPoints bounds={renderBounds} /> : null}

          {renderPoints.map((point, index) => (
            <CircleMarker
              key={point.id}
              center={[point.latitude, point.longitude]}
              radius={4}
              pathOptions={{
                color: colorForCluster(point.cluster ?? 0),
                fillColor: colorForCluster(point.cluster ?? 0),
                fillOpacity: 0.78
              }}
            >
              {!isSampled ? (
                <Popup>
                  <strong>Pothole #{index + 1}</strong>
                  <br />
                  Lat: {point.latitude.toFixed(6)}
                  <br />
                  Lon: {point.longitude.toFixed(6)}
                  <br />
                  Cluster: {Number.isInteger(point.cluster) ? point.cluster : 'Unassigned'}
                </Popup>
              ) : null}
            </CircleMarker>
          ))}
        </MapContainer>
      </main>
    </section>
  );
}

// ---------------------------------------------------------------------------
// Detection page
// ---------------------------------------------------------------------------
function DetectionPage({ liveLocation }) {
  const [selectedFile, setSelectedFile] = useState(null);
  const [previewUrl, setPreviewUrl] = useState('');
  const [imageSize, setImageSize] = useState({ width: 0, height: 0 });
  const [error, setError] = useState('');
  const [isLoading, setIsLoading] = useState(false);
  const [apiResponse, setApiResponse] = useState(null);
  const [potholeMarkers, setPotholeMarkers] = useState([]);
  const [confThreshold, setConfThreshold] = useState(0.15);
  const [clusterRadiusM, setClusterRadiusM] = useState(15);

  useEffect(() => {
    if (!selectedFile) {
      setPreviewUrl('');
      return undefined;
    }

    const objectUrl = URL.createObjectURL(selectedFile);
    setPreviewUrl(objectUrl);
    setImageSize({ width: 0, height: 0 });

    return () => URL.revokeObjectURL(objectUrl);
  }, [selectedFile]);

  function handlePreviewLoad(event) {
    setImageSize({
      width: event.currentTarget.naturalWidth,
      height: event.currentTarget.naturalHeight
    });
  }

  async function handleSubmit(event) {
    event.preventDefault();

    if (!selectedFile) {
      setError('Please choose an image first.');
      return;
    }

    setIsLoading(true);
    setError('');
    setApiResponse(null);
    setPotholeMarkers([]);

    try {
      const formData = new FormData();
      formData.append('file', selectedFile);

      const response = await fetch(`${PREDICTION_API_URL}?conf_threshold=${confThreshold}`, {
        method: 'POST',
        body: formData
      });

      if (!response.ok) {
        throw new Error(`Prediction request failed: ${response.status}`);
      }

      const prediction = await response.json();
      setApiResponse(prediction);

      if (!prediction?.success) {
        setPotholeMarkers([]);
        return;
      }

      // Build markers for ALL detections (pothole + obstacle)
      const markers = buildDetectionMarkers(prediction, liveLocation);
      setPotholeMarkers(markers);
    } catch (err) {
      setError(err instanceof Error ? err.message : 'Failed to run prediction');
    } finally {
      setIsLoading(false);
    }
  }

  // All detections (potholes + obstacles + waterlogging)
  const allDetections  = useMemo(() => extractAllDetections(apiResponse), [apiResponse]);
  const hasPotholes    = allDetections.length > 0;
  const riskClusters   = useMemo(
    () => clusterByRadius(potholeMarkers, clusterRadiusM),
    [potholeMarkers, clusterRadiusM],
  );
  const bboxOverlays = useMemo(() => {
    if (imageSize.width <= 0 || imageSize.height <= 0) {
      return [];
    }

    return allDetections
      .map((detection, index) => {
        if (!Array.isArray(detection.bbox_xyxy) || detection.bbox_xyxy.length !== 4) {
          return null;
        }

        const [x1, y1, x2, y2] = detection.bbox_xyxy.map(Number);

        if (![x1, y1, x2, y2].every(Number.isFinite)) {
          return null;
        }

        const colors = getDetectionColor(detection);
        return {
          id: `${index}-${detection.label ?? 'det'}-${x1}-${y1}-${x2}-${y2}`,
          left: (x1 / imageSize.width) * 100,
          top: (y1 / imageSize.height) * 100,
          width: ((x2 - x1) / imageSize.width) * 100,
          height: ((y2 - y1) / imageSize.height) * 100,
          confidence: Number(detection.confidence ?? 0),
          label: detectionDisplayLabel(detection),
          emoji: detectionEmoji(detection),
          detectionType: detection.detection_type ?? 'pothole',
          fillColor: colors.fill,
          borderColor: colors.border,
        };
      })
      .filter(Boolean);
  }, [imageSize.height, imageSize.width, allDetections]);

  return (
    <section className="view-shell">
      <header className="hero-card hero-card--split">
        <div>
          <p className="eyebrow">Upload & detect</p>
          <h1>Road Hazard Detection</h1>
          <p>Upload any road image — detects <strong>waterlogging</strong> 💧, <strong>potholes</strong> 🕳️ and obstacles: <strong>cone</strong> 🟡, <strong>barrel</strong> 🟣, <strong>barrier</strong> 🟠</p>
        </div>

        <div className="api-pill-group">
          <span className="api-pill">POST {PREDICTION_API_URL}</span>
          <span className="api-pill">multipart field: file</span>
          <span className="api-pill">source: localhost:8000/docs</span>
        </div>
      </header>

      <div className="content-grid">
        <section className="panel form-panel">
          <form className="upload-form" onSubmit={handleSubmit}>
            <label className="file-dropzone">
              <input
                type="file"
                accept="image/*"
                onChange={(event) => setSelectedFile(event.target.files?.[0] ?? null)}
              />
              <span className="file-dropzone-title">Choose a road image</span>
              <span className="file-dropzone-subtitle">Detects: waterlogging 💧 · pothole 🕳️ · cone 🟡 · barrel 🟣 · barrier 🟠</span>
            </label>

            {selectedFile ? (
              <div className="file-meta">
                <p>{selectedFile.name}</p>
                <p>{Math.round(selectedFile.size / 1024)} KB</p>
              </div>
            ) : null}

            <div className="conf-slider-wrapper">
              <div className="conf-slider-header">
                <label htmlFor="conf-slider" className="conf-slider-label">
                  🎯 Confidence Threshold
                </label>
                <span className="conf-slider-value">{Math.round(confThreshold * 100)}%</span>
              </div>
              <input
                id="conf-slider"
                type="range"
                min="0.05"
                max="0.95"
                step="0.01"
                value={confThreshold}
                onChange={e => setConfThreshold(parseFloat(e.target.value))}
                className="conf-slider"
              />
              <div className="conf-slider-hints">
                <span>5% — Detect everything</span>
                <span>95% — Only very sure</span>
              </div>
            </div>

            <div className="conf-slider-wrapper">
              <div className="conf-slider-header">
                <label htmlFor="radius-slider" className="conf-slider-label">
                  📍 Map Cluster Radius
                </label>
                <span className="conf-slider-value">{clusterRadiusM} m</span>
              </div>
              <input
                id="radius-slider"
                type="range"
                min="5"
                max="50"
                step="5"
                value={clusterRadiusM}
                onChange={e => setClusterRadiusM(Number(e.target.value))}
                className="conf-slider"
              />
              <div className="conf-slider-hints">
                <span>5 m — Fine grained</span>
                <span>50 m — Wide zone</span>
              </div>
            </div>

            <button type="submit" disabled={isLoading} className="primary-button">
              {isLoading ? 'Predicting...' : 'Run Prediction'}
            </button>
          </form>


          {previewUrl ? (
            <div className="preview-card">
              <p className="panel-label">Preview</p>
              <div className="preview-stage">
                <img src={previewUrl} alt="Selected upload preview" className="preview-image" onLoad={handlePreviewLoad} />
                {bboxOverlays.map((box, index) => (
                  <div
                    key={box.id}
                    className="bbox-overlay"
                    style={{
                      left: `${box.left}%`, top: `${box.top}%`,
                      width: `${box.width}%`, height: `${box.height}%`,
                      borderColor: box.borderColor,
                      background: `${box.fillColor}28`,
                    }}
                  >
                    <span className="bbox-overlay-label" style={{ background: box.borderColor }}>
                      {box.emoji} {box.label} #{index + 1}
                      {box.confidence > 0 ? ` · ${box.confidence.toFixed(2)}` : ''}
                    </span>
                  </div>
                ))}
              </div>
            {bboxOverlays.length > 0 && (
              <div style={{ display: 'flex', gap: 8, flexWrap: 'wrap', marginTop: 8, fontSize: '0.78rem' }}>
                {[
                  { color: '#38bdf8', label: '💧 Waterlogging' },
                  { color: '#ef4444', label: '🕳 Pothole' },
                  { color: '#f97316', label: '🚧 Barrier' },
                  { color: '#f59e0b', label: '🚧 Cone' },
                  { color: '#8b5cf6', label: '🚧 Barrel' },
                ].map(l => (
                  <span key={l.label} style={{ display: 'flex', alignItems: 'center', gap: 4 }}>
                    <span style={{ width: 12, height: 12, borderRadius: 2, background: l.color, display: 'inline-block' }} />
                    {l.label}
                  </span>
                ))}
              </div>
            )}
          </div>
          ) : null}


          {error ? <p className="error error--panel">{error}</p> : null}
        </section>

        <section className="panel results-panel">
          <div className="results-header">
            <div>
              <p className="panel-label">Detection output</p>
              <h2>{hasPotholes ? `${allDetections.length} detection(s) found` : 'No detections yet'}</h2>
            </div>
            <p className="results-subtitle">
              {apiResponse?.message ?? 'Upload an image to see detections.'}
            </p>
          </div>

          <div className="stats-row stats-row--compact">
            <p>Total: {apiResponse?.num_detections ?? 0}</p>
            <p>💧 Waterlogging: {apiResponse?.num_waterlogging ?? allDetections.filter(d => d.detection_type === 'waterlogging').length}</p>
            <p>🕳 Potholes: {apiResponse?.num_potholes ?? allDetections.filter(d => d.detection_type === 'pothole' || !d.detection_type).length}</p>
            <p>🚧 Obstacles: {apiResponse?.num_obstacles ?? allDetections.filter(d => d.detection_type === 'obstacle').length}</p>
            <p>API: {apiResponse?.success ? 'OK' : 'No'}</p>
          </div>

          {riskClusters.length > 0 && (
            <div className="risk-summary-row">
              {['high', 'medium', 'low'].map(risk => {
                const cnt = riskClusters.filter(c => c.risk === risk).length;
                if (cnt === 0) return null;
                const { bg, label } = RISK_META[risk];
                return (
                  <span key={risk} className="risk-badge" style={{ background: bg }}>
                    {cnt} {label}
                  </span>
                );
              })}
              <span style={{ fontSize: '0.72rem', color: 'var(--text-muted)', alignSelf: 'center', marginLeft: 4 }}>
                within {clusterRadiusM} m radius
              </span>
            </div>
          )}

          <div className="detection-list">
            {hasPotholes ? (
              allDetections.map((detection, index) => {
                const marker = potholeMarkers[index];
                const colors = getDetectionColor(detection);
                const emoji = detectionEmoji(detection);
                const displayLabel = detectionDisplayLabel(detection);
                const typeTag = detection.detection_type ?? 'pothole';
                return (
                  <article key={`${index}-${detection.label}-${detection.detection_type}`} className="detection-card" style={{ borderLeft: `4px solid ${colors.fill}` }}>
                    <div>
                      <p className="detection-title">
                        {emoji} {displayLabel} #{index + 1}
                        <span style={{ marginLeft: 6, background: colors.fill, color: '#fff', borderRadius: 4, padding: '1px 6px', fontSize: '0.7rem' }}>{typeTag}</span>
                      </p>
                      <p className="detection-meta">Confidence: {Number(detection.confidence ?? 0).toFixed(2)}</p>
                      {detection.severity && <p className="detection-meta">Severity: {detection.severity}</p>}
                    </div>
                    {marker && (
                      <div className="detection-coordinates">
                        <span>{marker.latitude.toFixed(6)}</span>
                        <span>{marker.longitude.toFixed(6)}</span>
                      </div>
                    )}
                  </article>
                );
              })
            ) : (
              <div className="empty-state">
                <p>No detections yet.</p>
                <p>Upload a road image to detect waterlogging 💧, potholes 🕳️, and obstacles 🚧.</p>
              </div>
            )}
          </div>
        </section>
      </div>

      <DetectionMap markers={potholeMarkers} liveLocation={liveLocation} clusterRadiusM={clusterRadiusM} />
    </section>
  );
}

// ---------------------------------------------------------------------------
// Geo status banner
// ---------------------------------------------------------------------------
function GeoStatusBanner({ geoStatus, geoError, location }) {
  if (geoStatus === 'live' && location) {
    return (
      <div className="geo-banner geo-banner--live">
        📍 Live GPS · {location.latitude.toFixed(5)}, {location.longitude.toFixed(5)}
        {location.accuracy ? ` · ±${Math.round(location.accuracy)} m` : ''}
      </div>
    );
  }

  if (geoStatus === 'requesting') {
    return <div className="geo-banner geo-banner--pending">⏳ Requesting location permission…</div>;
  }

  if (geoStatus === 'error') {
    return (
      <div className="geo-banner geo-banner--error">
        ⚠️ Location unavailable – {geoError || 'permission denied'}. Falling back to Patiala.
      </div>
    );
  }

  return null;
}

// ---------------------------------------------------------------------------
// Root
// ---------------------------------------------------------------------------
export default function App() {
  const [activeView, setActiveView] = useState('live');
  const { location, center, geoError, geoStatus } = useGeolocation();

  return (
    <div className="page">
      <header className="topbar">
        <div>
          <p className="eyebrow">Patiala pothole toolkit</p>
          <h1>Detect from image or inspect DBSCAN output</h1>
          <p>Switch between the original dataset map and the new image upload page.</p>
        </div>

        <nav className="view-switcher" aria-label="View switcher">
          <button
            type="button"
            className={activeView === 'live' ? 'view-switcher-button is-active' : 'view-switcher-button'}
            onClick={() => setActiveView('live')}
          >
            📷 Live Camera
          </button>
          <button
            type="button"
            className={activeView === 'prediction' ? 'view-switcher-button is-active' : 'view-switcher-button'}
            onClick={() => setActiveView('prediction')}
          >
            🖼 Image upload
          </button>
          <button
            type="button"
            className={activeView === 'dbscan' ? 'view-switcher-button is-active' : 'view-switcher-button'}
            onClick={() => setActiveView('dbscan')}
          >
            📍 DBSCAN map
          </button>
        </nav>
      </header>

      <GeoStatusBanner geoStatus={geoStatus} geoError={geoError} location={location} />

      {activeView === 'live'       && <LiveCameraPage liveLocation={location} />}
      {activeView === 'prediction' && <DetectionPage  liveLocation={location} />}
      {activeView === 'dbscan'     && <DbscanPage     liveLocation={location} />}
    </div>
  );
}
