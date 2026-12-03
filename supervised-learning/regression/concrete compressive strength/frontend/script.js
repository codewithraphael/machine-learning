const form = document.getElementById('prediction-form');

const result = document.getElementById('result');

const predictButton = document.getElementById('predict-button');

form.addEventListener('submit', async (event) => {
    event.preventDefault();

    const inputData = {
        cement: parseFloat(document.getElementById('cement').value),
        slag: parseFloat(document.getElementById('slag').value),
        flyash: parseFloat(document.getElementById('flyash').value),
        water: parseFloat(document.getElementById('water').value),
        superplasticizer: parseFloat(document.getElementById('superplasticizer').value),
        coarseaggregate: parseFloat(document.getElementById('coarseaggregate').value),
        fineaggregate: parseFloat(document.getElementById('fineaggregate').value),
        age: parseFloat(document.getElementById('age').value)
    };

    try {
        const response = await fetch('/predict', {
            method: 'POST',
            headers: {
                'Content-Type': 'application/json'
            },
            body: JSON.stringify(inputData)
        });
        const data = await response.json();
        result.innerHTML = `<p>Predicted Compressive Strength: ${data.strength.toFixed(2)} MPa</p>`;
    } catch (error) {
        console.error('Error:', error);
        result.innerHTML = '<p>Error occurred while making prediction.</p>';
    }
});
