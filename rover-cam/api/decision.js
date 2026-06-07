// Laptop POSTs decisions, iPhone GETs them to display
const fs = require('fs');
const path = '/tmp/latest_decision.json';

module.exports = async (req, res) => {
  res.setHeader('Access-Control-Allow-Origin', '*');
  res.setHeader('Access-Control-Allow-Methods', 'GET, POST, OPTIONS');
  res.setHeader('Access-Control-Allow-Headers', 'Content-Type');
  if (req.method === 'OPTIONS') return res.status(200).end();

  if (req.method === 'POST') {
    try {
      const body = typeof req.body === 'string' ? JSON.parse(req.body) : req.body;
      fs.writeFileSync(path, JSON.stringify(body));
      return res.status(200).json({ ok: true });
    } catch (e) {
      return res.status(400).json({ error: e.message });
    }
  }

  if (req.method === 'GET') {
    try {
      if (!fs.existsSync(path)) return res.status(200).json({});
      return res.status(200).json(JSON.parse(fs.readFileSync(path, 'utf8')));
    } catch {
      return res.status(200).json({});
    }
  }

  res.status(405).end();
};
