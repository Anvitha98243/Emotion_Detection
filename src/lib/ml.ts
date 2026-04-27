import * as tf from '@tensorflow/tfjs';

export const EMOTIONS = ["neutral", "happy", "sad", "angry", "fear"];

export class AudioML {
  private model: tf.Sequential;
  private examples: { xs: number[], y: number }[] = [];
  public isTrained = false;

  constructor() {
    this.model = tf.sequential();
    this.model.add(tf.layers.dense({ units: 64, activation: 'relu', inputShape: [64] }));
    this.model.add(tf.layers.dense({ units: 32, activation: 'relu' }));
    this.model.add(tf.layers.dense({ units: EMOTIONS.length, activation: 'softmax' }));
    this.model.compile({
      optimizer: tf.train.adam(0.01),
      loss: 'categoricalCrossentropy',
      metrics: ['accuracy']
    });
  }

  addExample(features: number[], emotionIndex: number) {
    this.examples.push({ xs: features, y: emotionIndex });
  }

  getExampleCounts() {
      const counts = Array(EMOTIONS.length).fill(0);
      this.examples.forEach(ex => counts[ex.y]++);
      return counts;
  }

  async train(onEpoch: (epoch: number, loss: number) => void) {
    if (this.examples.length === 0) throw new Error("No examples provided to train.");

    const xsArray = this.examples.map(ex => ex.xs);
    const ysArray = this.examples.map(ex => {
        const oneHot = Array(EMOTIONS.length).fill(0);
        oneHot[ex.y] = 1;
        return oneHot;
    });

    const xs = tf.tensor2d(xsArray);
    const ys = tf.tensor2d(ysArray);

    await this.model.fit(xs, ys, {
      epochs: 50,
      batchSize: 8,
      shuffle: true,
      callbacks: {
        onEpochEnd: (epoch, logs) => {
          if (logs) onEpoch(epoch, logs.loss);
        }
      }
    });

    this.isTrained = true;
    xs.dispose();
    ys.dispose();
  }

  predict(features: number[]) {
    if (!this.isTrained) return null;
    const xs = tf.tensor2d([features]);
    const preds = this.model.predict(xs) as tf.Tensor;
    const sorted = preds.argMax(-1).dataSync();
    preds.dispose();
    xs.dispose();
    return EMOTIONS[sorted[0]];
  }

  loadBaselineDataset() {
    this.reset();
    
    // Mathematically synthesizes simulated time-domain amplitude envelopes
    // replicating acoustic shapes of different emotions (Normalized 0.0 - 1.0)
    const generateSequence = (emotion: string) => {
        const arr = [];
        for (let i = 0; i < 64; i++) {
            let v = 0;
            const progress = i / 64;
            if (emotion === 'neutral') v = 0.3 + (Math.sin(progress * Math.PI) * 0.4) + (Math.random() * 0.1);
            else if (emotion === 'happy') v = 0.2 + (Math.abs(Math.sin(progress * Math.PI * 4)) * 0.6) + (Math.random() * 0.2); // Bouncy rhythm
            else if (emotion === 'sad') v = (0.8 * (1 - progress)) + (Math.random() * 0.1); // Slow decaying trail-off
            else if (emotion === 'angry') v = 0.7 + (Math.random() * 0.3); // High variance, sustained high energy
            else if (emotion === 'fear') v = Math.random() > 0.5 ? 0.8 + (Math.random()*0.2) : 0.1 + (Math.random()*0.2); // Erratic jitter
            arr.push(Math.min(1, Math.max(0, v)));
        }
        return arr;
    };

    EMOTIONS.forEach((emp, idx) => {
        // Generate 40 synthetic acoustic samples per emotion to pre-seed the Neural Network
        for(let i = 0; i < 40; i++) {
            this.addExample(generateSequence(emp), idx);
        }
    });
  }

  reset() {
      this.examples = [];
      this.isTrained = false;
  }
}

// Global Singleton
export const CustomVoiceML = new AudioML();

// Lightning-fast Time-Domain Envelope Extraction mapping Audio Blob into 64 mathematical features
export async function extractFeaturesFromBlob(blob: Blob): Promise<number[]> {
    const arrayBuffer = await blob.arrayBuffer();
    const ctx = new (window.AudioContext || (window as any).webkitAudioContext)(); 
    const audioBuffer = await ctx.decodeAudioData(arrayBuffer);
    const pcm = audioBuffer.getChannelData(0); // Float32Array [-1.0 to 1.0]
    
    // We downsample/bucket the PCM into 64 frame windows to create a mathematical envelope fingerprint
    const bins = 64;
    const chunkSize = Math.floor(pcm.length / bins);
    const features = [];
    
    for (let i = 0; i < bins; i++) {
        let sum = 0;
        let start = i * chunkSize;
        let end = start + chunkSize;
        for (let j = start; j < end; j++) {
            sum += Math.abs(pcm[j]);
        }
        features.push(sum / chunkSize);
    }
    
    // Min-Max Normalize features between 0 and 1 for strict Neural Net convergence
    const maxVal = Math.max(...features, 0.0001);
    return features.map(f => f / maxVal);
}
