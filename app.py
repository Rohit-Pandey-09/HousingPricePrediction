from flask import Flask, request, jsonify, render_template
import pickle
import pandas as pd
import sklearn
import numpy as np
from joblib import dump, load

# print("numpy", np.__version__)
# print("pandas", pd.__version__)
# print("sklearn", sklearn.__version__)

app = Flask(__name__)

# Load the trained model
model = load('pricePrediction.joblib')

@app.route('/')
def home():
    return render_template('index.html')

@app.route('/predict', methods=['POST'])
def predict():
    try:
        # Get form data
        bedrooms = float(request.form['bedrooms'])
        bathrooms = float(request.form['bathrooms'])
        living_area = float(request.form['living_area'])
        lot_area = float(request.form['lot_area'])
        floors = float(request.form['floors'])
        waterfront = float(request.form['waterfront'])
        views = float(request.form['views'])
        condition = float(request.form['condition'])
        grade = float(request.form['grade'])
        area_excl_basement = float(request.form['area_excl_basement'])
        basement_area = float(request.form['basement_area'])
        built_year = float(request.form['built_year'])
        renovation_year = float(request.form['renovation_year'])
        postal_code = request.form['postal_code']  # Keep as string for now
        living_area_renov = float(request.form['living_area_renov'])
        lot_area_renov = float(request.form['lot_area_renov'])
        schools_nearby = float(request.form['schools_nearby'])
        airport_distance = float(request.form['airport_distance'])
        
        # Create feature array in the same order as training data
        # Based on the dataset columns: number of bedrooms,number of bathrooms,living area,lot area,number of floors,waterfront present,number of views,condition of the house,grade of the house,Area of the house(excluding basement),Area of the basement,Built Year,Renovation Year,Postal Code,Lattitude,Longitude,living_area_renov,lot_area_renov,Number of schools nearby,Distance from the airport,Price
        
        # We need to handle postal code - since it's categorical, we'll need to encode it
        # For simplicity, we'll use a hash approach or convert to numeric if possible
        # But since we don't have the original preprocessing, we'll need to handle this
        
        # Let's check what features the model expects by looking at the dataset structure
        # From the dataset, we have these columns in order:
        feature_names = [
            'number of bedrooms', 'number of bathrooms', 'living area', 'lot area', 
            'number of floors', 'waterfront present', 'number of views', 
            'condition of the house', 'grade of the house', 
            'Area of the house(excluding basement)', 'Area of the basement', 
            'Built Year', 'Renovation Year', 'Postal Code', 'Lattitude', 'Longitude',
            'living_area_renov', 'lot_area_renov', 'Number of schools nearby', 
            'Distance from the airport'
        ]
        
        # For now, let's create a simplified approach - we'll need to handle the postal code
        # Since we don't have the original preprocessing pipeline, we'll make a simplified prediction
        # In a real scenario, you'd want to save and load the preprocessing steps too
        
        # Let's try to use the model directly with numeric features only first
        # We'll need to encode the postal code somehow
        
        # Simple approach: use hash of postal code modulo some value to get a numeric representation
        # This is not ideal but will work for demonstration
        postal_code_numeric = hash(postal_code) % 1000
        
        # We're missing latitude and longitude - let's set them to 0 for now
        # In a real app, you'd geocode the postal code or have these as inputs
        latitude = 0.0
        longitude = 0.0
        
        # Create feature array in the correct order
        features = [[
            bedrooms, bathrooms, living_area, lot_area, floors, waterfront, views,
            condition, grade, area_excl_basement, basement_area, built_year, 
            renovation_year, postal_code_numeric, latitude, longitude,
            living_area_renov, lot_area_renov, schools_nearby, airport_distance
        ]]
        
        # Make prediction
        prediction = model.predict(features)[0]
        
        # Format the prediction as currency
        formatted_price = f"₹{prediction:,.2f}"
        
        return render_template('index.html', prediction_text=f'Predicted House Price: {formatted_price}')
        
    except Exception as e:
        return render_template('index.html', error_text=f'Error making prediction: {str(e)}')

if __name__ == '__main__':
    app.run(debug=True, host='0.0.0.0', port=5001)

