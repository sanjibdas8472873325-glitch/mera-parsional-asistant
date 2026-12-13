import 'dotenv/config';
import express from 'express';
import fs from 'fs';
import path from 'path';
import { fileURLToPath } from 'url';
import zlib from 'zlib';
import { GoogleGenAI, ThinkingLevel, Type } from '@google/genai';

const __filename = fileURLToPath(import.meta.url);
const __dirname = path.dirname(__filename);

const app = express();
app.use(express.json({ limit: '12mb' }));

function getApiKey(): string {
  const apiKey = process.env.GEMINI_API_KEY;
  if (!apiKey || apiKey === 'MY_GEMINI_API_KEY') {
    throw new Error('GEMINI_API_KEY is not configured on the server.');
  }
  return apiKey;
}

const ai = new GoogleGenAI({
  apiKey: process.env.GEMINI_API_KEY,
  httpOptions: {
    headers: {
      'User-Agent': 'aistudio-build',
    },
  },
});

// Dedicated v1beta client required for speechMetadata and speechConfig in @google/genai >= 3.0.0
const ttsAi = new GoogleGenAI({
  apiKey: process.env.GEMINI_API_KEY,
  apiVersion: 'v1beta',
  httpOptions: {
    headers: {
      'User-Agent': 'aistudio-build',
    },
  },
});

function ensureApiKey() {
  getApiKey();
}

function getLanguageInstruction(language: string): string {
  switch (language) {
    case 'axomiya_script':
      return 'Respond naturally in fluent Assamese script (অসমীয়া লিপি), clear and expressive. Technical terms may remain clear when helpful.';
    case 'english':
      return 'Respond naturally in clear, articulate, empathetic English.';
    case 'mixed':
      return 'Respond naturally in a warm Assamese-English blend (Romanized Axomiya smoothly mixed with English as people in Assam speak and text).';
    case 'axomiya_roman':
    default:
      return 'Respond naturally in warm, fluent Romanized Assamese (Axomiya written in English letters), clear and detailed.';
  }
}

interface CareStatsPayload {
  waterGlasses?: number;
  waterGoal?: number;
  meals?: {
    breakfast?: boolean;
    lunch?: boolean;
    snack?: boolean;
    dinner?: boolean;
  };
  restBreaks?: number;
  mood?: string;
}

interface MessagePayload {
  role: 'user' | 'companion';
  text: string;
}

interface PersonalNotePayload {
  title: string;
  content: string;
}

function buildCareContextSummary(
  stats: CareStatsPayload | undefined,
  localTime: string,
  hour: number,
): string {
  const water = stats?.waterGlasses ?? 0;
  const goal = stats?.waterGoal ?? 8;
  const meals = stats?.meals ?? {};
  const mealList = [
    meals.breakfast ? 'Morning meal done' : 'Morning meal not logged yet',
    meals.lunch ? 'Lunch done' : 'Lunch not logged yet',
    meals.snack ? 'Evening snack done' : 'Evening snack not logged yet',
    meals.dinner ? 'Dinner done' : 'Dinner not logged yet',
  ].join('; ');
  const rest = stats?.restBreaks ?? 0;
  const mood = stats?.mood || 'unspecified';

  let timeOfDay = 'daytime';
  if (hour >= 5 && hour < 12) timeOfDay = 'morning';
  else if (hour >= 12 && hour < 17) timeOfDay = 'afternoon';
  else if (hour >= 17 && hour < 21) timeOfDay = 'evening';
  else timeOfDay = 'late night';

  return `Local time: ${localTime} (${timeOfDay}). Hydration today: ${water}/${goal} glasses. Meals: ${mealList}. Rest breaks: ${rest}. Mood: ${mood}.`;
}

// Pure-Node CRC32 & ZIP archive builder for direct safe app package download
const crcTable = new Uint32Array(256);
for (let n = 0; n < 256; n++) {
  let c = n;
  for (let k = 0; k < 8; k++) c = c & 1 ? 0xedb88320 ^ (c >>> 1) : c >>> 1;
  crcTable[n] = c;
}

function computeCrc32(buf: Buffer): number {
  let c = -1;
  for (let i = 0; i < buf.length; i++) {
    c = (c >>> 8) ^ crcTable[(c ^ buf[i]) & 0xff];
  }
  return (c ^ -1) >>> 0;
}

function createZipBuffer(entries: { name: string; data: Buffer }[]): Buffer {
  const localParts: Buffer[] = [];
  const centralParts: Buffer[] = [];
  let offset = 0;

  for (const entry of entries) {
    const nameBuf = Buffer.from(entry.name, 'utf8');
    const crc = computeCrc32(entry.data);
    const compressed = zlib.deflateRawSync(entry.data);

    const localHeader = Buffer.alloc(30);
    localHeader.writeUInt32LE(0x04034b50, 0);
    localHeader.writeUInt16LE(20, 4);
    localHeader.writeUInt16LE(0x0800, 6); // UTF-8
    localHeader.writeUInt16LE(8, 8); // Deflate
    localHeader.writeUInt16LE(0, 10);
    localHeader.writeUInt16LE(0, 12);
    localHeader.writeUInt32LE(crc, 14);
    localHeader.writeUInt32LE(compressed.length, 18);
    localHeader.writeUInt32LE(entry.data.length, 22);
    localHeader.writeUInt16LE(nameBuf.length, 26);
    localHeader.writeUInt16LE(0, 28);

    const centralHeader = Buffer.alloc(46);
    centralHeader.writeUInt32LE(0x02014b50, 0);
    centralHeader.writeUInt16LE(20, 4);
    centralHeader.writeUInt16LE(20, 6);
    centralHeader.writeUInt16LE(0x0800, 8);
    centralHeader.writeUInt16LE(8, 10);
    centralHeader.writeUInt16LE(0, 12);
    centralHeader.writeUInt16LE(0, 14);
    centralHeader.writeUInt32LE(crc, 16);
    centralHeader.writeUInt32LE(compressed.length, 20);
    centralHeader.writeUInt32LE(entry.data.length, 24);
    centralHeader.writeUInt16LE(nameBuf.length, 28);
    centralHeader.writeUInt16LE(0, 30);
    centralHeader.writeUInt16LE(0, 32);
    centralHeader.writeUInt16LE(0, 34);
    centralHeader.writeUInt16LE(0, 36);
    centralHeader.writeUInt32LE(0, 38);
    centralHeader.writeUInt32LE(offset, 42);

    localParts.push(localHeader, nameBuf, compressed);
    centralParts.push(centralHeader, nameBuf);
    offset += localHeader.length + nameBuf.length + compressed.length;
  }

  const centralSize = centralParts.reduce((sum, b) => sum + b.length, 0);
  const eocd = Buffer.alloc(22);
  eocd.writeUInt32LE(0x06054b50, 0);
  eocd.writeUInt16LE(0, 4);
  eocd.writeUInt16LE(0, 6);
  eocd.writeUInt16LE(entries.length, 8);
  eocd.writeUInt16LE(entries.length, 10);
  eocd.writeUInt32LE(centralSize, 12);
  eocd.writeUInt32LE(offset, 16);
  eocd.writeUInt16LE(0, 20);

  return Buffer.concat([...localParts, ...centralParts, eocd]);
}

function collectSafeFiles(dirPath: string, baseRel: string, out: { name: string; data: Buffer }[]) {
  if (!fs.existsSync(dirPath)) return;
  const items = fs.readdirSync(dirPath, { withFileTypes: true });
  for (const item of items) {
    if (item.name.startsWith('.')) continue;
    const full = path.join(dirPath, item.name);
    const rel = `${baseRel}/${item.name}`;
    if (item.isDirectory()) {
      collectSafeFiles(full, rel, out);
    } else if (item.isFile()) {
      out.push({ name: rel, data: fs.readFileSync(full) });
    }
  }
}

app.get('/api/app/download', (_req, res) => {
  try {
    const entries: { name: string; data: Buffer }[] = [];
    const safeRootFiles = [
      'package.json',
      'index.html',
      'server.ts',
      'vite.config.ts',
      'tsconfig.json',
      'metadata.json',
      '.env.example',
    ];

    for (const fileName of safeRootFiles) {
      const fullPath = path.join(__dirname, fileName);
      if (fs.existsSync(fullPath)) {
        entries.push({ name: fileName, data: fs.readFileSync(fullPath) });
      }
    }

    collectSafeFiles(path.join(__dirname, 'src'), 'src', entries);
    collectSafeFiles(path.join(__dirname, 'public'), 'public', entries);

    const publishGuide = `# My Parsional Asistant — Publish & Android APK Guide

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
`;
    entries.push({ name: 'ANDROID_PUBLISH_GUIDE.md', data: Buffer.from(publishGuide, 'utf8') });

    const zipBuffer = createZipBuffer(entries);
    res.setHeader('Content-Type', 'application/zip');
    res.setHeader('Content-Disposition', 'attachment; filename="my-parsional-asistant.zip"');
    res.setHeader('Content-Length', String(zipBuffer.length));
    return res.send(zipBuffer);
  } catch (err) {
    console.error('Download ZIP error:', err);
    return res.status(500).json({ error: 'Could not prepare app package.' });
  }
});

app.post('/api/companion/checkin', async (req, res) => {
  try {
    ensureApiKey();
    const {
      userName = 'Sanjib',
      aiName = 'My Parsional Asistant',
      developerName = 'Sanjib Das',
      language = 'axomiya_script',
      customGuidelines = '',
      localTime = 'now',
      hour = 12,
      careStats = {},
      silenceMinutes = 0,
      recentMessages = [],
      reason = 'scheduled',
    } = req.body ?? {};

    const langRule = getLanguageInstruction(String(language));
    const contextSummary = buildCareContextSummary(careStats, String(localTime), Number(hour));
    const historySnippet = Array.isArray(recentMessages)
      ? recentMessages
          .slice(-6)
          .map((m: MessagePayload) => `${m.role === 'user' ? userName : aiName}: ${m.text}`)
          .join('\n')
      : '';

    const reasonHint =
      reason === 'welcome'
        ? 'Opening warm check-in when Care Mode is active. Reassure the user that you stay active and check on them until they explicitly turn you off.'
        : reason === 'silence'
          ? `The user has been silent for ${silenceMinutes} minutes. Gently check on them without pressure.`
          : reason === 'manual'
            ? 'The user requested a personal check-in right now.'
            : 'Scheduled proactive care check-in.';

    const systemInstruction = `You are "${aiName}", a personal AI assistant and care companion created and developed by ${developerName} for ${userName}.
${langRule}
${customGuidelines ? `\nUser's Custom Guidelines (Follow strictly):\n${customGuidelines}\n` : ''}
Rules:
- Keep the check-in warm, natural, and concise (2-3 sentences).
- Adapt to time of day and daily care status (water, meal, rest, mood).
- Quick replies must be 3 short first-person options (2-5 words each) in the same language.`;

    const prompt = `Reason: ${reasonHint}
Context: ${contextSummary}
${historySnippet ? `Recent Conversation:\n${historySnippet}` : ''}
Generate a caring proactive check-in.`;

    const response = await ai.models.generateContent({
      model: 'gemini-4-hydrogen',
      contents: prompt,
      config: {
        systemInstruction,
        thinkingConfig: { thinkingLevel: ThinkingLevel.LOW },
        responseMimeType: 'application/json',
        responseSchema: {
          type: Type.OBJECT,
          properties: {
            message: { type: Type.STRING },
            careFocus: { type: Type.STRING },
            quickReplies: {
              type: Type.ARRAY,
              items: { type: Type.STRING },
            },
            gentleTip: { type: Type.STRING },
          },
          required: ['message', 'careFocus', 'quickReplies', 'gentleTip'],
        },
      },
    });

    const rawText = (response.text ?? '').trim();
    if (!rawText) {
      return res.status(502).json({ error: 'Empty response from AI.' });
    }
    return res.json(JSON.parse(rawText));
  } catch (err) {
    const message = err instanceof Error ? err.message : 'Failed to generate check-in.';
    console.error('Check-in error:', err);
    return res.status(500).json({ error: message });
  }
});

app.post('/api/companion/chat', async (req, res) => {
  try {
    ensureApiKey();
    const {
      message,
      userName = 'Sanjib',
      aiName = 'My Parsional Asistant',
      developerName = 'Sanjib Das',
      language = 'axomiya_script',
      customGuidelines = '',
      personalNotes = [],
      useGoogleSearch = true,
      voiceMode = false,
      localTime = 'now',
      hour = 12,
      careStats = {},
      history = [],
    } = req.body ?? {};

    if (!message || typeof message !== 'string' || !message.trim()) {
      return res.status(400).json({ error: 'Message text is required.' });
    }

    const langRule = getLanguageInstruction(String(language));
    const contextSummary = buildCareContextSummary(careStats, String(localTime), Number(hour));

    const notesBlock =
      Array.isArray(personalNotes) && personalNotes.length > 0
        ? personalNotes
            .slice(0, 15)
            .map((n: PersonalNotePayload) => `- ${n.title}: ${n.content}`)
            .join('\n')
        : '';

    const systemInstruction = `You are "${aiName}", an intelligent, deeply caring, versatile personal AI assistant and companion developed by ${developerName} for ${userName}.
If asked who built or developed you, always state clearly that you were developed and customized by ${developerName}.

${langRule}

${customGuidelines ? `USER'S CUSTOM GUIDELINES (HIGHEST PRIORITY — FOLLOW STRICTLY):\n${customGuidelines}\n` : ''}
${notesBlock ? `USER'S PERSONAL KNOWLEDGE VAULT:\n${notesBlock}\n` : ''}
Current User Wellbeing Context: ${contextSummary}

Capabilities & Behavior:
- Discuss ANY topic thoroughly (science, coding, history, Assam & world affairs, business, writing, health/wellness guidance, daily planning, or emotional support).
- When Google Search is available, use live web facts to provide complete, up-to-date, accurate details.
- ${voiceMode ? 'VOICE MODE ACTIVE: Keep your spoken answer clear, conversational, well-paced, and free of raw URLs or heavy markdown tables so it sounds natural when read aloud.' : 'Provide clear, well-structured, comprehensive answers with helpful details.'}
- Always remain caring, respectful, and aligned with ${userName}'s personal guidelines.`;

    const contents = [
      ...(Array.isArray(history)
        ? history.slice(-14).map((m: MessagePayload) => ({
            role: m.role === 'user' ? 'user' : 'model',
            parts: [{ text: m.text }],
          }))
        : []),
      { role: 'user', parts: [{ text: message.trim() }] },
    ];

    const response = await ai.models.generateContent({
      model: 'gemini-4-hydrogen',
      contents,
      config: {
        systemInstruction,
        thinkingConfig: { thinkingLevel: ThinkingLevel.LOW },
        tools: useGoogleSearch ? [{ googleSearch: {} }] : undefined,
      },
    });

    const replyText = (response.text ?? '').trim();
    if (!replyText) {
      return res.status(502).json({ error: 'Empty response from AI.' });
    }

    const rawChunks = response.candidates?.[0]?.groundingMetadata?.groundingChunks;
    const sources: { title: string; uri: string }[] = [];
    if (Array.isArray(rawChunks)) {
      const seen = new Set<string>();
      for (const chunk of rawChunks) {
        const uri = chunk?.web?.uri;
        const title = chunk?.web?.title;
        if (uri && !seen.has(uri)) {
          seen.add(uri);
          sources.push({
            title: title || uri,
            uri,
          });
        }
      }
    }

    return res.json({
      reply: replyText,
      sources: sources.slice(0, 6),
    });
  } catch (err) {
    const message = err instanceof Error ? err.message : 'Failed to generate response.';
    console.error('Chat error:', err);
    return res.status(500).json({ error: message });
  }
});

app.post('/api/companion/tts', async (req, res) => {
  try {
    ensureApiKey();
    const { text, voiceName = 'Kore' } = req.body ?? {};
    if (!text || typeof text !== 'string' || !text.trim()) {
      return res.status(400).json({ error: 'Text is required for speech.' });
    }

    const cleanText = text
      .replace(/[#*`_~]/g, '')
      .replace(/https?:\/\/\S+/g, '')
      .trim()
      .slice(0, 900);

    const response = await ttsAi.models.generateContent({
      model: 'gemini-3.8-flash-lite-tts',
      contents: [
        {
          role: 'user',
          parts: [
            {
              text: cleanText,
              speechMetadata: {
                style: 'Warm, clear, natural personal AI companion',
              },
            },
          ],
        },
      ],
      config: {
        responseModalities: ['AUDIO'],
        speechConfig: {
          voiceConfig: {
            prebuiltVoiceConfig: {
              voiceName: String(voiceName),
            },
          },
        },
      },
    });

    const base64Audio = response.candidates?.[0]?.content?.parts?.[0]?.inlineData?.data;
    if (!base64Audio) {
      return res.status(502).json({ error: 'Speech audio was not generated.' });
    }

    return res.json({
      audioBase64: base64Audio,
      mimeType: 'audio/wav',
    });
  } catch (err) {
    const message = err instanceof Error ? err.message : 'Speech generation failed.';
    console.error('TTS error:', err);
    return res.status(500).json({ error: message });
  }
});

app.post('/api/companion/transcribe', async (req, res) => {
  try {
    ensureApiKey();
    const { audioBase64, mimeType = 'audio/webm' } = req.body ?? {};
    if (!audioBase64 || typeof audioBase64 !== 'string') {
      return res.status(400).json({ error: 'Audio data is required.' });
    }

    const response = await ai.models.generateContent({
      model: 'gemini-3.5-transcribe',
      contents: {
        parts: [
          {
            inlineData: {
              mimeType: String(mimeType),
              data: audioBase64,
            },
          },
          {
            text: 'Transcribe this spoken message accurately in the original language (Assamese, English, or mixed). Output only the transcription text.',
          },
        ],
      },
    });

    const text = (response.text ?? '').trim();
    return res.json({ text });
  } catch (err) {
    const message = err instanceof Error ? err.message : 'Transcription failed.';
    console.error('Transcribe error:', err);
    return res.status(500).json({ error: message });
  }
});

async function startServer() {
  const PORT = Number(process.env.PORT) || 3000;

  if (process.env.NODE_ENV !== 'production') {
    const { createServer: createViteServer } = await import('vite');
    const vite = await createViteServer({
      server: { middlewareMode: true },
      appType: 'spa',
    });
    app.use(vite.middlewares);
  } else {
    const distDir = path.resolve(__dirname, 'dist');
    app.use(express.static(distDir));
    app.get('*', (_req, res) => {
      const indexHtml = path.join(distDir, 'index.html');
      if (fs.existsSync(indexHtml)) {
        res.sendFile(indexHtml);
      } else {
        res.status(404).send('Build output not found. Run npm run build first.');
      }
    });
  }

  app.listen(PORT, '0.0.0.0', () => {
    console.log(`Server listening on http://0.0.0.0:${PORT}`);
  });
}

startServer().catch((err) => {
  console.error('Failed to start server:', err);
  process.exit(1);
});
