# Banking Fraud Detection System

A full-stack Flask application for detecting fraudulent banking transactions using machine learning. The system includes role-based authentication with admin and user roles, transaction management, and real-time fraud detection.

## Features

- **Role-Based Authentication**
  - Admin: View all transactions, statistics, and fraud alerts
  - User: Register, login, make transactions, view personal history

- **Transaction Management**
  - Create transactions with type (PAYMENT, TRANSFER, CASH_OUT, DEBIT)
  - Real-time fraud detection using pre-trained ML model
  - Transaction history with fraud probability scores

- **Fraud Detection**
  - ML model integration (Random Forest Classifier)
  - Fraud probability calculation for each transaction
  - Automatic fraud flagging

- **Admin Dashboard**
  - View all transactions
  - Statistics: total transactions, fraud count, fraud percentage
  - Recent fraud alerts
  - Fraud analysis by transaction type

- **User Dashboard**
  - Make new transactions
  - View transaction history
  - See fraud status and probability for each transaction
  - Personal fraud statistics

## Project Structure

```
fraud_dashboard/
├── app.py                      # Main Flask application
├── model/                      # ML model files
│   ├── model.pkl              # Trained model
│   ├── encoder.pkl            # One-hot encoder
│   └── scaler.pkl             # Standard scaler
├── database/                   # SQLite database
│   └── database.db            # Database file (created automatically)
├── templates/                  # HTML templates
│   ├── login.html
│   ├── register.html
│   ├── admin_dashboard.html
│   ├── user_dashboard.html
│   ├── make_transaction.html
│   └── transaction_history.html
├── static/                     # Static files
│   └── style.css              # CSS styling
└── requirements.txt            # Python dependencies
```

## Installation

1. **Clone or download the project**

2. **Create a virtual environment (recommended)**
   ```bash
   python -m venv venv
   
   # On Windows
   venv\Scripts\activate
   
   # On Linux/Mac
   source venv/bin/activate
   ```

3. **Install dependencies**
   ```bash
   pip install -r requirements.txt
   ```

4. **Ensure model files exist**
   - The `model/` folder should contain:
     - `model.pkl`
     - `encoder.pkl`
     - `scaler.pkl`
   - If these files don't exist, train the model using `model/train_model.py`

## Running the Application

1. **Start the Flask server**
   ```bash
   python app.py
   ```

2. **Access the application**
   - Open your browser and go to: `http://localhost:5000`
   - The database and admin account will be created automatically on first run

## Default Admin Account

- **Username:** `admin`
- **Password:** `admin123`

⚠️ **Important:** Change the admin password in production!

## Usage

### For Users

1. **Register a new account**
   - Click "Register" on the login page
   - Fill in username, email, and password
   - Login with your credentials

2. **Make a transaction**
   - Go to "Make Transaction" from the dashboard
   - Fill in transaction details:
     - Type: PAYMENT, TRANSFER, CASH_OUT, or DEBIT
     - Amount: Transaction amount
     - Old Balance Origin: Balance before transaction
     - Old Balance Destination: Destination balance before transaction
     - Step: Hour of day (0-23)
   - Submit to get fraud prediction

3. **View transaction history**
   - Click "Transaction History" to see all your transactions
   - Fraudulent transactions are highlighted in red

### For Admins

1. **Login with admin credentials**
   - Use username: `admin` and password: `admin123`

2. **View dashboard**
   - See all transactions from all users
   - View statistics and fraud alerts
   - Analyze fraud patterns by transaction type

## Database Schema

### Users Table
- `id` (Primary Key)
- `username` (Unique)
- `email` (Unique)
- `password` (Hashed)
- `role` (admin/user)

### Transactions Table
- `id` (Primary Key)
- `user_id` (Foreign Key to Users)
- `type` (PAYMENT, TRANSFER, CASH_OUT, DEBIT)
- `amount`
- `oldbalanceOrg`
- `oldbalanceDest`
- `step` (Hour of day: 0-23)
- `isFraud` (0 or 1)
- `probability` (Fraud probability: 0.0-1.0)
- `timestamp` (Auto-generated)

## Model Information

The fraud detection model uses:
- **Algorithm:** Random Forest Classifier
- **Features:**
  - Transaction type (one-hot encoded)
  - Amount (scaled)
  - Old balance origin (scaled)
  - Old balance destination (scaled)
  - Step/hour of day (scaled)

## Security Features

- Password hashing using Werkzeug
- Session-based authentication
- Role-based access control
- SQL injection protection (SQLAlchemy ORM)
- Input validation

## Technologies Used

- **Backend:** Flask, SQLAlchemy
- **Frontend:** HTML, CSS, Jinja2 templates
- **Database:** SQLite
- **Machine Learning:** scikit-learn, pandas, numpy
- **Security:** Werkzeug (password hashing)

## Troubleshooting

1. **Model files not found**
   - Ensure `model.pkl`, `encoder.pkl`, and `scaler.pkl` exist in the `model/` folder
   - Train the model using `model/train_model.py` if needed

2. **Database errors**
   - Delete `database/database.db` and restart the application
   - Ensure the `database/` folder exists

3. **Port already in use**
   - Change the port in `app.py`: `app.run(debug=True, port=5001)`

## Future Enhancements

- Email notifications for fraud alerts
- Export transaction data to CSV
- Advanced fraud analytics and charts
- Multi-factor authentication
- API endpoints for external integration
- Real-time transaction monitoring

## License

This project is provided as-is for educational and demonstration purposes.

## Support

For issues or questions, please check the code comments or refer to Flask documentation.

---

**Note:** This is a demonstration system. For production use, implement additional security measures, use a production-grade database (PostgreSQL), and follow security best practices.


