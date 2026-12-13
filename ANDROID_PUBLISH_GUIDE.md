# My Parsional Asistant — Publish & Android APK Guide

1. Install dependencies & run locally:
   npm install
   # Set GEMINI_API_KEY in .env (see .env.example)
   npm run build
   NODE_ENV=production npm start

2. Direct Android Install (No Play Store needed):
   Host this app on any HTTPS URL (Cloud Run, Render, Railway, etc.), open the URL in Android Chrome, tap the 3-dot menu -> "Install app".

3. Build an Android APK / Play Store AAB with Capacitor or Bubblewrap:
   - Using Bubblewrap (wraps your live HTTPS PWA URL into a signed APK/AAB):
     npm i -g @bubblewrap/cli
     bubblewrap init --manifest https://YOUR_HOSTED_URL/manifest.webmanifest
     bubblewrap build
