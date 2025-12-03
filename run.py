"""
Quick start script for the Fraud Detection System
Run this file to start the application
"""
from app import app, init_db
import os

if __name__ == '__main__':
    # Ensure database directory exists
    os.makedirs('database', exist_ok=True)
    
    # Initialize database
    with app.app_context():
        init_db()
    
    print("\n" + "="*50)
    print("🚀 Fraud Detection System Starting...")
    print("="*50)
    print("\n📊 Admin Login Credentials:")
    print("   Username: admin")
    print("   Password: admin123")
    print("\n🌐 Server running at: http://localhost:5000")
    print("="*50 + "\n")
    
    app.run(debug=True, host='0.0.0.0', port=5000)


