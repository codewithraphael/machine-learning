const form = document.getElementById('prediction-form');

const result = document.getElementById('result');

const predictButton = document.getElementById('predict-button');

form.addEventListener('submit', async (event) => {
    
    //prevent page reload
    event.preventDefault();

    // collect user input
    const inputData = {
        cement: Number(document.getElementById('cement').value),
        slag: Number(document.getElementById('slag').value),
        flyash: Number(document.getElementById('flyash').value),
        water: Number(document.getElementById('water').value),
        superplasticizer: Number(document.getElementById('superplasticizer').value),
        coarseaggregate: Number(document.getElementById('coarseaggregate').value),
        fineaggregate: Number(document.getElementById('fineaggregate').value),
        age: Number(document.getElementById('age').value)
    };

    try {

        // loading state
        predictButton.disabled = true;
        predictButton.textContent = 'Predicting...';
        result.innerHTML = '';

        // send request to FastAPI backend
        const response = await fetch('/predict', {
            method: 'POST',
            headers: {
                'Content-Type': 'application/json'
            },
            body: JSON.stringify(inputData)
        });

        // convert response to JSON
        const data = await response.json();
        result.innerHTML = `<p>Predicted Compressive Strength: ${data.strength.toFixed(2)} MPa</p>`;
    } catch (error) {
        console.error('Error:', error);
        result.innerHTML = '<p>Error occurred while making prediction.</p>';
    } finally {
        // reset loading state
        predictButton.disabled = false;
        predictButton.textContent = 'Predict Strength';
    }
});
