document.getElementById('prediction-form').addEventListener('submit', async function(event) {
    event.preventDefault();

    const form = event.target;
    const formData = new FormData(form);
    const data = Object.fromEntries(formData.entries());

    // Convert numerical inputs to appropriate types (handle empty strings)
    for (const key in data) {
        if (form.elements[key].type === 'number') {
            data[key] = data[key] === '' ? null : parseFloat(data[key]);
        }
    }


    try {
        const response = await fetch('/predict', { // Assuming Flask backend is served on the same host/port
            method: 'POST',
            headers: {
                'Content-Type': 'application/json'
            },
            body: JSON.stringify(data)
        });

        const result = await response.json();

        const predictionResultDiv = document.getElementById('prediction-result');
        if (result.error) {
            predictionResultDiv.textContent = 'Error: ' + result.error;
            predictionResultDiv.style.color = 'red';
        } else {
            predictionResultDiv.textContent = 'Predicted Price: $' + result.prediction[0].toFixed(2);
            predictionResultDiv.style.color = 'green';
        }

    } catch (error) {
        const predictionResultDiv = document.getElementById('prediction-result');
        predictionResultDiv.textContent = 'Error connecting to the backend: ' + error;
        predictionResultDiv.style.color = 'red';
    }
});
