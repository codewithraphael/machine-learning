const form = document.getElementById('prediction-form');

const result = document.getElementById('result');

const predictButton = document.getElementById('predict-button');

form.addEventListener('submit', async (event) => {
    event.preventDefault();

    if (!form.reportValidity()) {
        return;
    }

    const formData = new FormData(form);
    const inputData = Object.fromEntries(
        Array.from(formData.entries(), ([name, value]) => [name, Number(value)])
    );

    if (!Object.values(inputData).every(Number.isFinite)) {
        result.textContent = 'Prediction failed: enter a valid number for every mix component.';
        result.classList.add('error');
        return;
    }

    try {
        predictButton.disabled = true;
        predictButton.querySelector('.button-label').textContent = 'Estimating...';
        result.textContent = '';
        result.classList.remove('error');

        const response = await fetch('/predict', {
            method: 'POST',
            headers: {
                'Content-Type': 'application/json'
            },
            body: JSON.stringify(inputData)
        });

        let data;
        try {
            data = await response.json();
        } catch {
            throw new Error(`The server returned an invalid response (HTTP ${response.status}).`);
        }

        if (!response.ok) {
            const detail = typeof data.detail === 'string'
                ? data.detail
                : `Request failed (HTTP ${response.status}).`;
            throw new Error(detail);
        }

        if (typeof data.predicted_strength !== 'number' || !Number.isFinite(data.predicted_strength)) {
            throw new Error('The server response did not contain a valid predicted strength.');
        }

        result.textContent = `Estimated compressive strength: ${data.predicted_strength.toFixed(2)} MPa`;
    } catch (error) {
        console.error('Error:', error);
        result.textContent = `Prediction failed: ${error instanceof Error ? error.message : 'An unexpected error occurred.'}`;
        result.classList.add('error');
    } finally {
        predictButton.disabled = false;
        predictButton.querySelector('.button-label').textContent = 'Estimate strength';
    }
});
