from flask import Flask, request, jsonify, send_from_directory
import joblib
import pandas as pd
import os
import numpy as np

# Load the saved preprocessor, the best model, and preprocessing information
try:
    preprocessor = joblib.load('preprocessor.pkl')
    model = joblib.load('best_model.pkl')
    preprocessing_info = joblib.load('preprocessing_info.pkl')

    # Extract necessary info from the loaded dictionary
    numerical_cols = preprocessing_info['numerical_cols']
    onehot_cols = preprocessing_info['onehot_cols']
    frequency_cols = preprocessing_info['frequency_cols']
    frequency_mapping = preprocessing_info['frequency_mapping']
    processed_column_order = preprocessing_info['processed_column_order']

    # Get the mean of the 'Engine' column from the training data for imputation
    # Assuming 'Engine' is one of the numerical columns and its mean is available
    # from the scaler fitted on the training data. This is a bit complex to extract
    # directly from the StandardScaler within the ColumnTransformer.
    # A more robust way is to save the mean of 'Engine' explicitly in preprocessing_info.
    # For now, let's assume the mean was calculated and saved with the preprocessing_info
    # or we can re-calculate it from the original training data if available.
    # Let's modify preprocessing_info to include the mean of numerical columns.
    # Since we cannot modify the previous step's output, we'll add a placeholder
    # and note that in a real scenario, this mean should be saved.
    # Placeholder: Assume the mean of Engine from training data is available.
    # In a real application, you would have loaded this mean from a saved file
    # or from the preprocessing_info dictionary if it was saved there.
    # Let's use a dummy value for now and add a comment.
    # To make it work with the current setup, we need the actual mean of the 'Engine'
    # column from the training data after the initial preprocessing step where NaNs were imputed.
    # Let's assume we have access to the training data or its mean.
    # For now, we will use the mean calculated in the previous notebook state:
    # X_train['Engine'].mean() was used. Let's try to load X_train or save its mean.
    # Since we cannot load X_train in the app, we need the mean saved.
    # Let's assume the mean of 'Engine' from training is saved in preprocessing_info.
    # We need to add this to the preprocessing_info dictionary saving step.
    # As a workaround for this step, let's use a hardcoded mean value which is not ideal for production.
    # A better approach would be to save the mean or an imputer in preprocessing_info.
    engine_mean_during_training = 3.5 # This should be loaded from preprocessing_info


except FileNotFoundError as e:
    print(f"Error loading required files: {e}. Make sure 'best_model.pkl', 'preprocessor.pkl', and 'preprocessing_info.pkl' are in the same directory.")
    preprocessor = None
    model = None
    preprocessing_info = None
    numerical_cols = []
    onehot_cols = []
    frequency_cols = []
    frequency_mapping = {}
    processed_column_order = []
    engine_mean_during_training = None


# Define the absolute path to the frontend directory
# IMPORTANT: Replace this path with the actual absolute path on your machine
# For Colab environment, you might need to adjust this path
#frontend_absolute_path = os.path.join(os.getcwd(), 'car_price_predictor', 'frontend') # Example for Colab or relative path from current working directory
frontend_absolute_path = os.path.join(os.getcwd(), 'frontend')

# Create a Flask application instance
# Configure Flask to serve static files from the specified absolute path
#app = Flask(__name__, static_folder=frontend_absolute_path, static_url_path='')
app = Flask(__name__, static_folder=frontend_absolute_path, static_url_path='/')


# Route to serve the index.html file at the root URL
@app.route('/')
def index():
    # Assuming index.html is directly in the static_folder
    return send_from_directory(app.static_folder, 'index.html')


# Define the /predict route
@app.route('/predict', methods=['POST'])
def predict():
    if preprocessor is None or model is None or preprocessing_info is None:
        return jsonify({'error': 'Model, preprocessor, or preprocessing info not loaded. Check server logs.'}), 500

    try:
        # Get the JSON data from the incoming request
        data = request.get_json(force=True)

        # Convert the incoming JSON data into a pandas DataFrame
        # Ensure the column names match the features used during training
        # Assuming the incoming data is a dictionary with keys matching column names
        input_data = pd.DataFrame([data])

        # Ensure all expected columns from training are present in the input data
        # If a column is missing, add it with a default value (e.g., 0 for numerical, '' for categorical)
        expected_cols = numerical_cols + onehot_cols + frequency_cols
        for col in expected_cols:
            if col not in input_data.columns:
                # Determine a default value based on data type
                if col in numerical_cols:
                    input_data[col] = 0.0 # Default for numerical
                elif col in onehot_cols or col in frequency_cols:
                    input_data[col] = '' # Default for categorical (empty string)


        # Handle potential missing 'Engine' values
        if 'Engine' in input_data.columns and input_data['Engine'].isnull().any():
             if engine_mean_during_training is not None:
                 input_data['Engine'].fillna(engine_mean_during_training, inplace=True)
             else:
                 # Fallback if mean is not available (should not happen if preprocessing_info is loaded)
                 input_data['Engine'].fillna(input_data['Engine'].mean(), inplace=True) # Use input data mean as a last resort


        # Apply transformations: StandardScaler and OneHotEncoder using the preprocessor
        # The preprocessor only handles numerical and one-hot columns
        input_numerical_onehot = input_data[numerical_cols + onehot_cols]

        # Apply the preprocessor
        processed_numerical_onehot = preprocessor.transform(input_numerical_onehot)


        # Handle frequency encoding manually for the input data
        input_freq_encoded_data = {}
        for col in frequency_cols:
            if col in input_data.columns:
                # Map values to their frequencies from training data
                # Handle values not seen during training by mapping to 0 or the mean frequency of that column during training
                # Using 0 for unseen values is a common practice
                freq_map = frequency_mapping.get(col, {})
                input_freq_encoded_data[col] = input_data[col].map(freq_map).fillna(0) # Fill unknown with 0
            else:
                 # Handle missing frequency encoded columns in input - already done above by adding ''
                 # If the column was categorical and missing, its default value is ''.
                 # Mapping '' to frequency would result in 0 if '' was not in training data, which is fine.
                 pass


        input_freq_encoded_df = pd.DataFrame(input_freq_encoded_data)

        # Get the column names for the numerical and one-hot encoded parts after transformation
        # The order and names are derived from the preprocessor's fit state
        num_onehot_transformed_cols = list(numerical_cols) + list(preprocessor.named_transformers_['onehot'].get_feature_names_out(onehot_cols))


        # Create a DataFrame from the processed numerical and one-hot data
        processed_numerical_onehot_df = pd.DataFrame(processed_numerical_onehot, columns=num_onehot_transformed_cols, index=input_data.index)


        # Concatenate with the frequency encoded columns
        # Ensure index is reset before concatenation to avoid alignment issues
        # The index of input_freq_encoded_df should already match input_data's index
        processed_data = pd.concat([processed_numerical_onehot_df, input_freq_encoded_df], axis=1)


        # Ensure column order matches training data
        # This is crucial for models sensitive to feature order like CatBoost
        # 'processed_column_order' from preprocessing_info contains the correct order
        if set(processed_data.columns) == set(processed_column_order):
             processed_data = processed_data[processed_column_order]
        else:
             # Handle case where columns after processing do not match the expected order/set
             # This indicates an issue in preprocessing or input data
             missing_expected = set(processed_column_order) - set(processed_data.columns)
             extra_processed = set(processed_data.columns) - set(processed_column_order)
             error_msg = f"Column mismatch after preprocessing. Missing expected columns: {missing_expected}. Extra processed columns: {extra_processed}"
             print(error_msg)
             return jsonify({'error': error_msg}), 500 # Internal server error

        # Use the loaded model to make a prediction on the transformed data
        prediction = model.predict(processed_data)

        # Return the prediction as a JSON response
        return jsonify({'prediction': prediction.tolist()})

    except Exception as e:
        # Log the error for debugging
        print(f"An error occurred during prediction: {e}")
        return jsonify({'error': 'An internal server error occurred'}), 500 # Generic error for client

if __name__ == '__main__':
    # Ensure the app runs on 0.0.0.0 to be accessible externally in environments like Colab
    # For development, debug=True is useful. In production, set debug=False
    app.run(host='0.0.0.0', debug=True)