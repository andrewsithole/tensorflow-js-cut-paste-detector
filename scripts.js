// 1. Generate Training Data
function generateTrainingData() {
    const data = [];

    // Normal typing patterns (label: 0)
    for (let i = 0; i < 50; i++) {
        data.push({
            typingSpeed: 120 + Math.random() * 100,  // 120-220 ms per char
            backspaces: Math.floor(Math.random() * 5), // 0-4 backspaces
            fieldTime: 5 + Math.random() * 10,        // 5-15 seconds
            pauseCount: Math.floor(Math.random() * 3), // 0-2 pauses
            label: 0
        });
    }

    // Suspicious patterns (label: 1)
    for (let i = 0; i < 50; i++) {
        data.push({
            typingSpeed: 400 + Math.random() * 300,   // 400-700 ms (too fast/copy-paste)
            backspaces: Math.random() > 0.7 ? Math.floor(Math.random() * 20) : 0, // Many or none
            fieldTime: Math.random() * 3,              // 0-3 seconds (too quick)
            pauseCount: Math.random() > 0.5 ? 0 : 8,  // No pauses or too many
            label: 1
        });
    }

    return data;
}

// 2. Prepare Data for TensorFlow
function prepareData(data) {
    // Shuffle
    data.sort(() => Math.random() - 0.5);

    // Separate features and labels
    const features = data.map(d => [
        d.typingSpeed / 1000,  // Normalize
        d.backspaces / 20,
        d.fieldTime / 15,
        d.pauseCount / 10
    ]);

    const labels = data.map(d => d.label);

    // Convert to tensors
    const xs = tf.tensor2d(features);
    const ys = tf.tensor2d(labels, [labels.length, 1]);

    return { xs, ys };
}

// 3. Create and Train Model
async function createAndTrainModel() {
    const model = tf.sequential({
        layers: [
            tf.layers.dense({ inputShape: [4], units: 8, activation: 'relu' }),
            tf.layers.dense({ units: 4, activation: 'relu' }),
            tf.layers.dense({ units: 1, activation: 'sigmoid' })
        ]
    });

    model.compile({
        optimizer: tf.train.adam(0.01),
        loss: 'binaryCrossentropy',
        metrics: ['accuracy']
    });

    // Generate and prepare data
    const trainingData = generateTrainingData();
    const { xs, ys } = prepareData(trainingData);

    // Train (takes ~30 seconds)
    console.log('Training model...');
    await model.fit(xs, ys, {
        epochs: 50,
        batchSize: 10,
        shuffle: true,
        callbacks: {
            onEpochEnd: (epoch, logs) => {
                if (epoch % 10 === 0) {
                    console.log(`Epoch ${epoch}: loss = ${logs.loss.toFixed(4)}, accuracy = ${logs.acc.toFixed(4)}`);
                }
            }
        }
    });

    console.log('Training complete!');

    // Cleanup
    xs.dispose();
    ys.dispose();

    return model;
}

// 4. Track User Input and Predict
class FormFieldTracker {
    constructor(inputElement, model) {
        this.input = inputElement;
        this.model = model;
        this.startTime = null;
        this.typingSpeed = [];
        this.backspaces = 0;
        this.pauseCount = 0;
        this.lastKeyTime = null;

        this.attachListeners();
    }

    attachListeners() {
        this.input.addEventListener('focus', () => {
            this.startTime = Date.now();
            this.lastKeyTime = Date.now();
        });

        this.input.addEventListener('keydown', (e) => {
            const now = Date.now();

            if (this.lastKeyTime) {
                const speed = now - this.lastKeyTime;
                this.typingSpeed.push(speed);

                // Detect pause (> 2 seconds between keys)
                if (speed > 2000) {
                    this.pauseCount++;
                }
            }

            if (e.key === 'Backspace') {
                this.backspaces++;
            }

            this.lastKeyTime = now;
        });

        this.input.addEventListener('input', () => {
            this.predict();
        });
    }

    getAverageTypingSpeed() {
        if (this.typingSpeed.length === 0) return 0;
        return this.typingSpeed.reduce((a, b) => a + b, 0) / this.typingSpeed.length;
    }

    async predict() {
        if (!this.startTime || this.typingSpeed.length < 3) return;

        const fieldTime = (Date.now() - this.startTime) / 1000;
        const avgSpeed = this.getAverageTypingSpeed();

        // Prepare features
        const features = tf.tensor2d([[
            avgSpeed / 1000,
            this.backspaces / 20,
            fieldTime / 15,
            this.pauseCount / 10
        ]]);

        // Get prediction
        const prediction = this.model.predict(features);
        const score = (await prediction.data())[0];

        // Apply visual feedback
        this.applyVisualFeedback(score);

        // Cleanup
        features.dispose();
        prediction.dispose();
    }

    applyVisualFeedback(score) {
        // score: 0 = normal, 1 = suspicious
        this.input.classList.remove('field-normal', 'field-warning', 'field-suspicious');

        if (score < 0.3) {
            this.input.classList.add('field-normal');
            this.input.style.borderColor = '#10b981'; // green
            this.input.style.boxShadow = '0 0 0 3px rgba(16, 185, 129, 0.1)';
        } else if (score < 0.7) {
            this.input.classList.add('field-warning');
            this.input.style.borderColor = '#f59e0b'; // yellow
            this.input.style.boxShadow = '0 0 0 3px rgba(245, 158, 11, 0.1)';
        } else {
            this.input.classList.add('field-suspicious');
            this.input.style.borderColor = '#ef4444'; // red
            this.input.style.boxShadow = '0 0 0 3px rgba(239, 68, 68, 0.1)';
        }

        // Show confidence
        const confidence = Math.round((1 - Math.abs(score - 0.5) * 2) * 100);
        this.input.setAttribute('data-confidence', `${confidence}%`);
    }
}

// 5. Initialize
let model;

async function init() {
    console.log('Loading TensorFlow.js...');

    // Train model
    model = await createAndTrainModel();

    // Attach to form fields
    const nameField = document.getElementById('name');
    const emailField = document.getElementById('email');

    new FormFieldTracker(nameField, model);
    new FormFieldTracker(emailField, model);

    console.log('Ready! Start typing in the form fields.');
}

// Call init when page loads
init();