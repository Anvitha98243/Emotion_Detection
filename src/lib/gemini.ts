import { GoogleGenAI, Type, Modality } from "@google/genai";

const ai = new GoogleGenAI({ apiKey: process.env.GEMINI_API_KEY });

export async function analyzeVoice(base64Data: string, mimeType: string, forcedEmotion?: string, conversationHistory?: {role: string, content: string}[]) {
  const promptConfig = {
    responseMimeType: "application/json",
    responseSchema: {
      type: Type.OBJECT,
      properties: {
        transcript: {
          type: Type.STRING,
          description: "The transcribed text of what the user said.",
        },
        emotion: {
          type: Type.STRING,
          description: "The emotion of the user.",
        },
        aiTone: {
          type: Type.STRING,
          description: "The intended psychological emotional tone of your reply (e.g. calm, supportive, reassuring, enthusiastic, polite).",
        },
        language: {
          type: Type.STRING,
          description: "The detected language of the user's speech.",
        },
        reply: {
          type: Type.STRING,
          description: "A smart, context-aware reply to the user, in the SAME language they spoke, tailored to their detected emotion.",
        },
      },
      required: ["transcript", "emotion", "aiTone", "language", "reply"],
    },
    systemInstruction: `You are an advanced emotional intelligence assistant capable of analyzing voice tone.

${conversationHistory && conversationHistory.length > 0 ? `CONVERSATION HISTORY (for context-aware replies):
${conversationHistory.map(m => `${m.role.toUpperCase()}: ${m.content}`).join('\n')}

Use this history to give contextually aware, personalized replies. Reference past topics naturally when relevant.` : ''}

${forcedEmotion ? `CRITICAL INSTRUCTION: A Custom local ML model has explicitly detected the user's emotion as: "${forcedEmotion}". NEVER deviate from this emotion. Return this EXACT emotion string in the JSON "emotion" field.` : ''}

CRITICAL RESPONSE RULES:
* DO NOT mirror the user's negative emotion.
* Always respond in a psychologically appropriate way:
- If user is ANGRY: Respond calmly, de-escalate, do NOT sound angry.
- If user is SAD: Be supportive, encouraging, and uplifting.
- If user is FEARFUL: Be reassuring, comforting, and reduce anxiety.
- If user is HAPPY: Match their energy and respond positively.
- If user is NEUTRAL: Be helpful and polite.
* Your tone must be emotionally intelligent, like a supportive human.
* Keep responses natural and conversational.
* Reply in the SAME LANGUAGE as the user.`
  };

  const response = await ai.models.generateContent({
    model: "gemini-3-flash-preview",
    contents: {
      parts: [
        { inlineData: { data: base64Data, mimeType } },
        { text: `Listen to this audio. First, transcribe exactly what the user said. Then, identify the language. ${forcedEmotion ? `The emotion is ALREADY classified as "${forcedEmotion}". Use this to guide your reply.` : 'Then, detect the emotion purely based on their tone of voice.'} Finally, generate a smart, helpful reply in the same language. Output as JSON.` },
      ],
    },
    config: promptConfig,
  });

  return JSON.parse(response.text || "{}");
}

export async function generateSpeech(text: string, emotion: string) {
  const response = await ai.models.generateContent({
    model: "gemini-3.1-flash-tts-preview",
    contents: [
      {
        parts: [
          { text: `Speak this sentence with a psychologically appropriate tone (e.g. calm for anger, supportive for sadness, matching happy energy). Sentence: ${text}` },
        ],
      },
    ],
    config: {
      responseModalities: [Modality.AUDIO],
      speechConfig: {
        voiceConfig: {
          prebuiltVoiceConfig: { voiceName: "Kore" },
        },
      },
    },
  });

  const base64Audio = response.candidates?.[0]?.content?.parts?.[0]?.inlineData?.data;
  return base64Audio;
}

export async function translateToEnglish(text: string) {
  const response = await ai.models.generateContent({
    model: "gemini-3-flash-preview",
    contents: `Translate the following text into English. Only return the English translation and nothing else. Do not wrap in quotes.\n\nText: ${text}`,
  });
  return response.text?.trim() || "";
}

export async function generateMemoryInsight(history: {role: string, content: string, emotion?: string}[]) {
  if (history.length === 0) return "";
  const summary = history.map(m => `${m.role === 'user' ? 'User' : 'AI'} (${m.emotion || 'neutral'}): ${m.content}`).join('\n');
  const response = await ai.models.generateContent({
    model: "gemini-3-flash-preview",
    contents: `Analyze this voice conversation and give a short psychological insight (3-4 sentences max). Mention the emotional journey, any patterns you notice, and one positive observation. Keep it warm and human.\n\nConversation:\n${summary}`,
  });
  return response.text?.trim() || "";
}

export async function getSongSuggestion(emotion: string, transcript: string) {
  const response = await ai.models.generateContent({
    model: "gemini-3-flash-preview",
    contents: `You are a world-class music DJ. Based on this person's emotion and what they said, suggest ONE perfect song.

Emotion: ${emotion}
What they said: "${transcript}"

Respond ONLY as valid JSON (no markdown, no backticks):
{"title":"Song Title","artist":"Artist Name","vibe":"One sentence describing why this song matches their mood","emoji":"one relevant emoji"}

Rules:
- Pick real, well-known songs
- Match the emotion deeply: sad = emotional ballad, angry = intense rock/rap, happy = upbeat pop, fear = ambient/calming, neutral = chill lo-fi
- Make the vibe description witty and fun`,
  });

  try {
    const text = response.text?.trim() || "";
    const clean = text.replace(/```json|```/g, "").trim();
    return JSON.parse(clean) as { title: string; artist: string; vibe: string; emoji: string };
  } catch {
    return null;
  }
}