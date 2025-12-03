import os
from flask import Flask, render_template, request, redirect, url_for, session, flash
from flask_sqlalchemy import SQLAlchemy
from werkzeug.security import generate_password_hash, check_password_hash
from datetime import datetime, timedelta
import logging
import pickle
import numpy as np
from sqlalchemy import func, case

# ==============================
# Flask App Setup
# ==============================
app = Flask(__name__)
app.config['SECRET_KEY'] = 'your-secret-key-change-in-production'

# ===== Database setup =====
basedir = os.path.abspath(os.path.dirname(__file__))
db_folder = os.path.join(basedir, 'database')
os.makedirs(db_folder, exist_ok=True)
db_file = os.path.join(db_folder, 'database.db')
app.config['SQLALCHEMY_DATABASE_URI'] = f"sqlite:///{db_file}"
app.config['SQLALCHEMY_TRACK_MODIFICATIONS'] = False

# ===== Logging setup =====
log_folder = os.path.join(basedir, 'logs')
os.makedirs(log_folder, exist_ok=True)
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
    handlers=[
        logging.FileHandler(os.path.join(log_folder, 'admin_deposits.log')),
        logging.StreamHandler()
    ]
)

db = SQLAlchemy(app)

# ==============================
# Database Models
# ==============================
class User(db.Model):
    __tablename__ = 'users'
    id = db.Column(db.Integer, primary_key=True)
    username = db.Column(db.String(80), unique=True, nullable=False)
    email = db.Column(db.String(120), unique=True, nullable=False)
    password = db.Column(db.String(255), nullable=False)
    role = db.Column(db.String(20), nullable=False, default='user')
    balance = db.Column(db.Float, nullable=True, default=None)  # None means not set yet
    transactions = db.relationship('Transaction', backref='user', lazy=True)

class Transaction(db.Model):
    __tablename__ = 'transactions'
    id = db.Column(db.Integer, primary_key=True)
    user_id = db.Column(db.Integer, db.ForeignKey('users.id'), nullable=False)
    type = db.Column(db.String(20), nullable=False)
    amount = db.Column(db.Float, nullable=False)
    oldbalanceOrg = db.Column(db.Float, nullable=False)
    oldbalanceDest = db.Column(db.Float, nullable=False)
    step = db.Column(db.Integer, nullable=False)
    isFraud = db.Column(db.Integer, nullable=False, default=0)
    probability = db.Column(db.Float, nullable=False, default=0.0)
    receiver_username = db.Column(db.String(80), nullable=True)  # For TRANSFER type
    timestamp = db.Column(db.DateTime, nullable=False, default=datetime.utcnow)

# ==============================
# Load ML models
# ==============================
def load_models():
    try:
        model = pickle.load(open("model/model.pkl", "rb"))
        encoder = pickle.load(open("model/encoder.pkl", "rb"))
        scaler = pickle.load(open("model/scaler.pkl", "rb"))
        return model, encoder, scaler
    except Exception as e:
        print(f"Error loading models: {e}")
        return None, None, None

model, encoder, scaler = load_models()

def predict_fraud(trans_type, amount, oldbalanceOrg, oldbalanceDest, step):
    if model is None or encoder is None or scaler is None:
        return 0, 0.0
    try:
        type_encoded = encoder.transform([[trans_type]]).toarray()
        numeric_scaled = scaler.transform([[amount, oldbalanceOrg, oldbalanceDest, step]])
        X = np.hstack((type_encoded, numeric_scaled))
        prediction = model.predict(X)[0]
        probability = model.predict_proba(X)[0][1]
        return int(prediction), float(probability)
    except Exception as e:
        print(f"Error in prediction: {e}")
        return 0, 0.0

# ==============================
# Authentication Decorators
# ==============================
from functools import wraps

def login_required(f):
    @wraps(f)
    def decorated_function(*args, **kwargs):
        if 'user_id' not in session:
            flash('Please login to access this page.', 'warning')
            return redirect(url_for('login'))
        return f(*args, **kwargs)
    return decorated_function

def admin_required(f):
    @wraps(f)
    def decorated_function(*args, **kwargs):
        if 'user_id' not in session:
            flash('Please login to access this page.', 'warning')
            return redirect(url_for('login'))
        user = User.query.get(session['user_id'])
        if user.role != 'admin':
            flash('Access denied. Admin privileges required.', 'danger')
            return redirect(url_for('user_dashboard'))
        return f(*args, **kwargs)
    return decorated_function

# ==============================
# Routes
# ==============================
@app.route('/')
def index():
    if 'user_id' in session:
        user = User.query.get(session['user_id'])
        if user.role == 'admin':
            return redirect(url_for('admin_dashboard'))
        else:
            return redirect(url_for('user_dashboard'))
    return render_template('home.html')

@app.route('/login', methods=['GET', 'POST'])
def login():
    if 'user_id' in session:
        return redirect(url_for('index'))
    if request.method == 'POST':
        username = request.form.get('username')
        password = request.form.get('password')
        if not username or not password:
            flash('Please fill in all fields.', 'danger')
            return render_template('login.html')
        user = User.query.filter_by(username=username).first()
        if user and check_password_hash(user.password, password):
            session['user_id'] = user.id
            session['username'] = user.username
            session['role'] = user.role
            flash(f'Welcome back, {user.username}!', 'success')
            return redirect(url_for('admin_dashboard' if user.role=='admin' else 'user_dashboard'))
        else:
            flash('Invalid username or password.', 'danger')
    return render_template('login.html')

@app.route('/register', methods=['GET', 'POST'])
def register():
    if 'user_id' in session:
        return redirect(url_for('index'))
    if request.method == 'POST':
        username = request.form.get('username')
        email = request.form.get('email')
        password = request.form.get('password')
        confirm_password = request.form.get('confirm_password')
        if not username or not email or not password:
            flash('Please fill in all fields.', 'danger')
            return render_template('register.html')
        if password != confirm_password:
            flash('Passwords do not match.', 'danger')
            return render_template('register.html')
        if len(password) < 6:
            flash('Password must be at least 6 characters.', 'danger')
            return render_template('register.html')
        if User.query.filter_by(username=username).first():
            flash('Username already exists.', 'danger')
            return render_template('register.html')
        if User.query.filter_by(email=email).first():
            flash('Email already exists.', 'danger')
            return render_template('register.html')
        hashed_password = generate_password_hash(password)
        new_user = User(username=username, email=email, password=hashed_password, role='user')
        db.session.add(new_user)
        db.session.commit()
        flash('Registration successful! Please login.', 'success')
        return redirect(url_for('login'))
    return render_template('register.html')

@app.route('/logout')
def logout():
    session.clear()
    flash('You have been logged out.', 'info')
    return redirect(url_for('login'))

@app.route('/user/set-initial-balance', methods=['GET', 'POST'])
@login_required
def set_initial_balance():
    """Set initial balance for first-time users"""
    user = User.query.get(session['user_id'])
    if user.role == 'admin':
        return redirect(url_for('admin_dashboard'))
    
    # If balance already set, redirect to dashboard
    if user.balance is not None:
        return redirect(url_for('user_dashboard'))
    
    if request.method == 'POST':
        try:
            initial_balance = float(request.form.get('initial_balance', 0))
            if initial_balance < 0:
                flash('Balance cannot be negative.', 'danger')
                return render_template('set_initial_balance.html')
            
            user.balance = initial_balance
            db.session.commit()
            db.session.refresh(user)  # Refresh to get latest data
            flash(f'Initial balance set successfully: ${initial_balance:,.2f}', 'success')
            return redirect(url_for('user_dashboard'))
        except ValueError:
            flash('Please enter a valid number.', 'danger')
        except Exception as e:
            db.session.rollback()
            flash('An error occurred. Please try again.', 'danger')
    
    return render_template('set_initial_balance.html')

@app.route('/user/dashboard')
@login_required
def user_dashboard():
    user = User.query.get(session['user_id'])
    if user.role == 'admin':
        return redirect(url_for('admin_dashboard'))
    
    # Check if balance is set, redirect if not
    if user.balance is None:
        flash('Please set your initial balance to continue.', 'info')
        return redirect(url_for('set_initial_balance'))
    
    transactions = Transaction.query.filter_by(user_id=user.id).order_by(Transaction.timestamp.desc()).limit(10).all()
    total_transactions = Transaction.query.filter_by(user_id=user.id).count()
    fraud_transactions = Transaction.query.filter_by(user_id=user.id, isFraud=1).count()
    fraud_percentage = (fraud_transactions / total_transactions * 100) if total_transactions > 0 else 0
    return render_template('user_dashboard.html',
                           user=user,
                           transactions=transactions,
                           total_transactions=total_transactions,
                           fraud_transactions=fraud_transactions,
                           fraud_percentage=round(fraud_percentage,2))

@app.route('/user/make-transaction', methods=['GET', 'POST'])
@login_required
def make_transaction():
    """
    Make transaction with live balance system and fraud detection.
    - Uses current balance from database (no manual entry)
    - Looks up receiver by username for TRANSFER type
    - Only updates balances if transaction is not fraudulent
    - Uses atomic database transactions for safety
    """
    user = User.query.get(session['user_id'])
    if user.role == 'admin':
        return redirect(url_for('admin_dashboard'))
    
    # Check if balance is set
    if user.balance is None:
        flash('Please set your initial balance first.', 'warning')
        return redirect(url_for('set_initial_balance'))
    
    if request.method == 'POST':
        try:
            # Get form data
            trans_type = request.form.get('type', '').strip().upper()
            amount = float(request.form.get('amount', 0))
            step = int(request.form.get('step', 0))
            receiver_username = request.form.get('receiver_username', '').strip() if trans_type == 'TRANSFER' else None
            
            # Validation
            if not trans_type or amount <= 0 or step < 0 or step > 23:
                flash('Please fill in all fields correctly.', 'danger')
                return render_template('make_transaction.html', user=user)
            
            if trans_type not in ['PAYMENT', 'TRANSFER', 'CASH_OUT', 'DEBIT']:
                flash('Invalid transaction type.', 'danger')
                return render_template('make_transaction.html', user=user)
            
            # For TRANSFER, receiver username is required
            if trans_type == 'TRANSFER' and not receiver_username:
                flash('Receiver username is required for TRANSFER transactions.', 'danger')
                return render_template('make_transaction.html', user=user)
            
            # Get current balance from database (atomic read)
            sender_balance = float(user.balance)
            
            # Check sufficient balance for outgoing transactions
            if trans_type in ['TRANSFER', 'CASH_OUT', 'DEBIT']:
                if sender_balance < amount:
                    flash(f'Insufficient balance. Current balance: ${sender_balance:,.2f}', 'danger')
                    return render_template('make_transaction.html', user=user)
            
            # Get receiver balance (for TRANSFER) or set to 0 for other types
            receiver_balance = 0.0
            receiver_user = None
            
            if trans_type == 'TRANSFER':
                receiver_user = User.query.filter_by(username=receiver_username).first()
                if not receiver_user:
                    flash(f'Receiver username "{receiver_username}" not found.', 'danger')
                    return render_template('make_transaction.html', user=user)
                if receiver_user.id == user.id:
                    flash('Cannot transfer to yourself.', 'danger')
                    return render_template('make_transaction.html', user=user)
                if receiver_user.balance is None:
                    flash(f'Receiver "{receiver_username}" has not set their initial balance yet.', 'danger')
                    return render_template('make_transaction.html', user=user)
                receiver_balance = float(receiver_user.balance)
            
            # Store old balances for ML model prediction
            oldbalanceOrg = sender_balance
            oldbalanceDest = receiver_balance
            
            # Predict fraud using ML model
            is_fraud, probability = predict_fraud(trans_type, amount, oldbalanceOrg, oldbalanceDest, step)
            
            # Use database transaction for atomicity
            try:
                # Create transaction record
                new_transaction = Transaction(
                    user_id=user.id,
                    type=trans_type,
                    amount=amount,
                    oldbalanceOrg=oldbalanceOrg,
                    oldbalanceDest=oldbalanceDest,
                    step=step,
                    isFraud=is_fraud,
                    probability=probability,
                    receiver_username=receiver_username
                )
                db.session.add(new_transaction)
                
                # Only update balances if transaction is NOT fraudulent
                if not is_fraud:
                    if trans_type == 'TRANSFER':
                        # Deduct from sender, add to receiver
                        user.balance = sender_balance - amount
                        receiver_user.balance = receiver_balance + amount
                    elif trans_type in ['CASH_OUT', 'DEBIT']:
                        # Deduct from sender only
                        user.balance = sender_balance - amount
                    # PAYMENT type doesn't change balance (merchant payment)
                    # Note: For PAYMENT, balance remains same as it's a payment to merchant
                
                # Commit all changes atomically
                db.session.commit()
                
                # Refresh user object to get latest balance
                db.session.refresh(user)
                if receiver_user:
                    db.session.refresh(receiver_user)
                
                # Success message
                if is_fraud:
                    flash(f'Transaction cancelled! Fraud probability: {probability:.2%}', 'danger')
                else:
                    new_balance = float(user.balance)
                    flash(f'Transaction successful. New balance: ${new_balance:,.2f}. Fraud probability: {probability:.2%}', 'success')
                
                return redirect(url_for('user_dashboard'))
                
            except Exception as e:
                # Rollback on any error
                db.session.rollback()
                flash(f'Transaction failed: {str(e)}', 'danger')
                return render_template('make_transaction.html', user=user)
                
        except ValueError:
            flash('Please enter valid numbers for amount and step.', 'danger')
            return render_template('make_transaction.html', user=user)
        except Exception as e:
            db.session.rollback()
            flash(f'An error occurred: {str(e)}', 'danger')
            return render_template('make_transaction.html', user=user)
    
    # GET request - show form with current balance
    return render_template('make_transaction.html', user=user)

@app.route('/user/transaction-history')
@login_required
def transaction_history():
    user = User.query.get(session['user_id'])
    if user.role == 'admin':
        return redirect(url_for('admin_dashboard'))
    transactions = Transaction.query.filter_by(user_id=user.id).order_by(Transaction.timestamp.desc()).all()
    return render_template('transaction_history.html', user=user, transactions=transactions)

@app.route('/admin/dashboard')
@admin_required
def admin_dashboard():
    # Basic transaction data
    transactions = Transaction.query.order_by(Transaction.timestamp.desc()).limit(50).all()
    total_transactions = Transaction.query.count()
    fraud_transactions = Transaction.query.filter_by(isFraud=1).count()
    fraud_percentage = (fraud_transactions / total_transactions * 100) if total_transactions > 0 else 0
    recent_fraud = Transaction.query.filter_by(isFraud=1).order_by(Transaction.timestamp.desc()).limit(10).all()

    # Fraud data by type (for pie chart)
    fraud_by_type = db.session.query(
        Transaction.type,
        func.count(Transaction.id).label('count')
    ).filter_by(isFraud=1).group_by(Transaction.type).all()

    # Transaction statistics for the last 7 days
    seven_days_ago = datetime.utcnow() - timedelta(days=6)  # include today and 6 previous days

    # Aggregate daily legitimate and fraud counts (last 7 days)
    daily_q = db.session.query(
        func.date(Transaction.timestamp).label('date'),
        func.sum(case((Transaction.isFraud == 0, 1), else_=0)).label('legitimate'),
        func.sum(case((Transaction.isFraud == 1, 1), else_=0)).label('fraud')
    ).filter(
        Transaction.timestamp >= seven_days_ago
    ).group_by(
        func.date(Transaction.timestamp)
    ).order_by(
        func.date(Transaction.timestamp)
    ).all()

    # Build a full date range for the last 7 days (strings 'YYYY-MM-DD')
    today = datetime.utcnow().date()
    date_range = [(today - timedelta(days=i)).strftime('%Y-%m-%d') for i in range(6, -1, -1)]

    # Initialize lists with zeros and fill with query results
    daily_legit = [0] * 7
    daily_fraud = [0] * 7
    for row in daily_q:
        # row.date may be a date object or string; normalize to 'YYYY-MM-DD'
        row_date = row.date
        if hasattr(row_date, 'strftime'):
            date_str = row_date.strftime('%Y-%m-%d')
        else:
            date_str = str(row_date)
        if date_str in date_range:
            idx = date_range.index(date_str)
            daily_legit[idx] = int(row.legitimate or 0)
            daily_fraud[idx] = int(row.fraud or 0)

    # Transaction amounts / counts by type (optional additional stat)
    amount_by_type = db.session.query(
        Transaction.type,
        func.sum(Transaction.amount).label('total_amount'),
        func.count(Transaction.id).label('count')
    ).group_by(Transaction.type).all()

    # Recent admin deposits for audit
    recent_admin_deposits = Transaction.query.filter_by(type='ADMIN_DEPOSIT')\
                            .order_by(Transaction.timestamp.desc()).limit(10).all()

    # Admin deposit summary (count)
    total_admin_deposits = db.session.query(func.count(Transaction.id)).filter_by(type='ADMIN_DEPOSIT').scalar() or 0

    # User statistics
    total_users = User.query.count()
    active_users = User.query.filter(User.balance.isnot(None)).count()

    # Render template — pass the correctly named variables (chart_dates = date_range)
    return render_template('admin_dashboard.html',
                        transactions=transactions,
                        total_transactions=total_transactions,
                        fraud_transactions=fraud_transactions,
                        fraud_percentage=round(fraud_percentage, 2),
                        recent_fraud=recent_fraud,
                        fraud_by_type=fraud_by_type,
                        recent_admin_deposits=recent_admin_deposits,
                        # New data for charts
                        chart_dates=date_range,
                        daily_legit=daily_legit,
                        daily_fraud=daily_fraud,
                        amount_by_type=amount_by_type,
                        total_users=total_users,
                        active_users=active_users,
                        total_admin_deposits=total_admin_deposits)

@app.route('/admin/deposit', methods=['GET', 'POST'])
@admin_required
def admin_deposit():
    """
    Admin deposit feature: Add money to any user account without fraud detection.
    Only accessible to admin users.
    """
    admin_user = User.query.get(session['user_id'])
    
    if request.method == 'POST':
        try:
            # Get form data
            target_username = request.form.get('username', '').strip()
            deposit_amount = request.form.get('amount', '').strip()
            
            # Validation
            if not target_username:
                flash('Please enter a username.', 'danger')
                return render_template('admin_deposit.html')
            
            if not deposit_amount:
                flash('Please enter a deposit amount.', 'danger')
                return render_template('admin_deposit.html')
            
            try:
                deposit_amount = float(deposit_amount)
            except ValueError:
                flash('Please enter a valid number for the deposit amount.', 'danger')
                return render_template('admin_deposit.html')
            
            if deposit_amount <= 0:
                flash('Deposit amount must be positive.', 'danger')
                return render_template('admin_deposit.html')
            
            # Validate username exists
            target_user = User.query.filter_by(username=target_username).first()
            if not target_user:
                flash(f'User "{target_username}" not found.', 'danger')
                return render_template('admin_deposit.html')
            
            # Get current balance (handle None case)
            old_balance = target_user.balance if target_user.balance is not None else 0.0
            new_balance = old_balance + deposit_amount
            
            # Get current hour for step field
            current_hour = datetime.now().hour
            
            # Use database transaction for atomicity
            try:
                # Update user balance
                target_user.balance = new_balance
                
                # Create transaction record (no fraud detection)
                new_transaction = Transaction(
                    user_id=target_user.id,
                    type='ADMIN_DEPOSIT',
                    amount=deposit_amount,
                    oldbalanceOrg=old_balance,
                    oldbalanceDest=new_balance,
                    step=current_hour,
                    isFraud=0,
                    probability=0.0,
                    receiver_username=None
                )
                db.session.add(new_transaction)
                
                # Commit all changes atomically
                db.session.commit()
                
                # Refresh target user to get latest balance
                db.session.refresh(target_user)
                
                # Log the deposit for audit purposes
                logging.info(
                    f"ADMIN_DEPOSIT: Admin '{admin_user.username}' (ID: {admin_user.id}) "
                    f"deposited ${deposit_amount:,.2f} to user '{target_user.username}' (ID: {target_user.id}). "
                    f"Old balance: ${old_balance:,.2f}, New balance: ${new_balance:,.2f}"
                )
                
                # Success message
                flash(
                    f'Deposit successful! Added ${deposit_amount:,.2f} to {target_username}. '
                    f'New balance: ${new_balance:,.2f}',
                    'success'
                )
                
                return redirect(url_for('admin_dashboard'))
                
            except Exception as e:
                # Rollback on any error
                db.session.rollback()
                logging.error(f"Error processing admin deposit: {str(e)}")
                flash(f'Transaction failed: {str(e)}', 'danger')
                return render_template('admin_deposit.html')
                
        except Exception as e:
            db.session.rollback()
            logging.error(f"Error in admin deposit route: {str(e)}")
            flash(f'An error occurred: {str(e)}', 'danger')
            return render_template('admin_deposit.html')
    
    # GET request - show deposit form
    return render_template('admin_deposit.html')

# ==============================
# Initialize Database
# ==============================
def init_db():
    with app.app_context():
        db.create_all()
        admin = User.query.filter_by(role='admin').first()
        if not admin:
            admin = User(username='admin', email='admin@frauddetection.com',
                         password=generate_password_hash('admin123'), role='admin')
            db.session.add(admin)
            db.session.commit()
            print("✅ Admin created: username='admin', password='admin123'")
        print("✅ Database initialized!")

# ==============================
# Run App
# ==============================
if __name__ == '__main__':
    init_db()
    app.run(debug=True, host='0.0.0.0', port=5000)
