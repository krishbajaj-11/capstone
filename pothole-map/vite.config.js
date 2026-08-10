import fs from 'node:fs';
import path from 'node:path';
import { defineConfig } from 'vite';
import react from '@vitejs/plugin-react';
import basicSsl from '@vitejs/plugin-basic-ssl';

function dbscanApiPlugin() {
  return {
    name: 'dbscan-api',
    configureServer(server) {
      server.middlewares.use('/api/dbscan-points', (req, res) => {
        const candidates = [
          path.resolve(process.cwd(), '../out/gpu_dbscan_points.csv'),
          path.resolve(process.cwd(), '../out/cpu_dbscan_points.csv')
        ];

        const available = candidates
          .filter((filePath) => fs.existsSync(filePath))
          .map((filePath) => ({
            filePath,
            mtime: fs.statSync(filePath).mtimeMs
          }))
          .sort((a, b) => b.mtime - a.mtime);

        if (available.length === 0) {
          res.statusCode = 404;
          res.setHeader('Content-Type', 'application/json');
          res.end(JSON.stringify({ error: 'No DBSCAN output found in ../out' }));
          return;
        }

        const latest = available[0].filePath;
        const csv = fs.readFileSync(latest, 'utf8');
        res.statusCode = 200;
        res.setHeader('Content-Type', 'text/csv; charset=utf-8');
        res.setHeader('X-Dbscan-File', path.basename(latest));
        res.end(csv);
      });
    }
  };
}

export default defineConfig({
  plugins: [react(), basicSsl(), dbscanApiPlugin()],
  server: {
    host: true,          // expose on all interfaces (LAN), so phone can connect
    strictPort: false,
    proxy: {
      // Live camera page uses /predict (relative URL → no mixed-content block)
      '/predict': {
        target: 'http://localhost:8000',
        changeOrigin: true,
        secure: false,
      },
      '/api/predict': {
        target: 'http://localhost:8000',
        changeOrigin: true,
        secure: false
      }
    }
  }
});
