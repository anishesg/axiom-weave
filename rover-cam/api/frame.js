// Serverless relay: iPhone POSTs frames, laptop GETs latest frame
// Uses /tmp for storage (shared within same Lambda container)

const fs = require('fs');
const path = '/tmp/latest_frame.txt';

module.exports = async (req, res) => {
  // CORS
  res.setHeader('Access-Control-Allow-Origin', '*');
  res.setHeader('Access-Control-Allow-Methods', 'GET, POST, OPTIONS');
  res.setHeader('Access-Control-Allow-Headers', 'Content-Type');
  if (req.method === 'OPTIONS') return res.status(200).end();

  if (req.method === 'POST') {
    // iPhone sends frame as JSON { data: "base64..." }
    try {
      const body = req.body;
      const data = typeof body === 'string' ? JSON.parse(body) : body;
      let frame = data.data || data.frame || '';
      // Strip data URL prefix if present
      if (frame.startsWith('data:')) frame = frame.split(',')[1] || frame;
      fs.writeFileSync(path, frame);
      fs.writeFileSync(path + '.ts', Date.now().toString());
      return res.status(200).json({ ok: true, size: frame.length });
    } catch (e) {
      return res.status(400).json({ error: e.message });
    }
  }

  if (req.method === 'GET') {
    try {
      if (!fs.existsSync(path)) return res.status(200).json({ frame: null });
      const frame = fs.readFileSync(path, 'utf8');
      const ts = fs.existsSync(path + '.ts') ? parseInt(fs.readFileSync(path + '.ts', 'utf8')) : 0;
      return res.status(200).json({ frame, ts, age_ms: Date.now() - ts });
    } catch (e) {
      return res.status(200).json({ frame: null, error: e.message });
    }
  }

  res.status(405).end();
};
