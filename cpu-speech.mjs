import english, { englishEnsemble } from "./english-speech.mjs";
import { createSpeechRenderer } from "./speech-engine.mjs";

export const renderSpeech = createSpeechRenderer(english, englishEnsemble());
