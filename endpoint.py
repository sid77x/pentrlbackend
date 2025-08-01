from flask import Flask, request, jsonify
import sqlite3
import json
import os
from datetime import datetime
from contextlib import contextmanager

app = Flask(__name__)

# Database file path
DB_PATH = 'pentrl.db'

def init_database():
    """Initialize the SQLite database with required tables"""
    conn = sqlite3.connect(DB_PATH)
    cursor = conn.cursor()
    
    # Create training_runs table
    cursor.execute('''
        CREATE TABLE IF NOT EXISTS training_runs (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            training_start_time TEXT NOT NULL,
            training_end_time TEXT,
            environment TEXT NOT NULL,
            algorithm TEXT NOT NULL,
            hyperparameters TEXT,
            total_timesteps INTEGER,
            total_episodes INTEGER,
            final_avg_reward REAL,
            best_reward REAL,
            worst_reward REAL,
            reward_std REAL,
            received_at TEXT NOT NULL
        )
    ''')
    
    # Create training_logs table
    cursor.execute('''
        CREATE TABLE IF NOT EXISTS training_logs (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            training_run_id INTEGER NOT NULL,
            timestep INTEGER NOT NULL,
            timestamp TEXT NOT NULL,
            metrics TEXT NOT NULL,
            FOREIGN KEY (training_run_id) REFERENCES training_runs (id)
        )
    ''')
    
    # Create checkpoints table
    cursor.execute('''
        CREATE TABLE IF NOT EXISTS checkpoints (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            training_run_id INTEGER NOT NULL,
            timestep INTEGER NOT NULL,
            timestamp TEXT NOT NULL,
            model_path TEXT NOT NULL,
            model_size_mb REAL,
            FOREIGN KEY (training_run_id) REFERENCES training_runs (id)
        )
    ''')
    
    conn.commit()
    conn.close()

@contextmanager
def get_db_connection():
    """Context manager for database connections"""
    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row  # This enables column access by name
    try:
        yield conn
    finally:
        conn.close()

# Initialize database on startup
init_database()

@app.route('/', methods=['GET'])
def welcome():
    """Welcome endpoint"""
    return "Hello, welcome to pentrl backend"

@app.route('/training-data', methods=['POST'])
def receive_training_data():
    """Endpoint to receive training data JSON"""
    try:
        # Get JSON data from request
        data = request.get_json()
        
        if not data:
            return jsonify({
                'error': 'No JSON data provided',
                'status': 'failed'
            }), 400
        
        with get_db_connection() as conn:
            cursor = conn.cursor()
            
            # Insert training run
            training_summary = data.get('training_summary', {})
            cursor.execute('''
                INSERT INTO training_runs (
                    training_start_time, training_end_time, environment, algorithm,
                    hyperparameters, total_timesteps, total_episodes, final_avg_reward,
                    best_reward, worst_reward, reward_std, received_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            ''', (
                data.get('training_start_time'),
                training_summary.get('training_end_time'),
                data.get('environment', 'Unknown'),
                data.get('algorithm', 'Unknown'),
                json.dumps(data.get('hyperparameters', {})),
                training_summary.get('total_timesteps'),
                training_summary.get('total_episodes'),
                training_summary.get('final_avg_reward'),
                training_summary.get('best_reward'),
                training_summary.get('worst_reward'),
                training_summary.get('reward_std'),
                datetime.now().isoformat()
            ))
            
            training_run_id = cursor.lastrowid
            
            # Insert training logs
            for log_entry in data.get('training_logs', []):
                cursor.execute('''
                    INSERT INTO training_logs (training_run_id, timestep, timestamp, metrics)
                    VALUES (?, ?, ?, ?)
                ''', (
                    training_run_id,
                    log_entry['timestep'],
                    log_entry['timestamp'],
                    json.dumps(log_entry['metrics'])
                ))
            
            # Insert checkpoints
            for checkpoint_entry in data.get('checkpoints', []):
                cursor.execute('''
                    INSERT INTO checkpoints (training_run_id, timestep, timestamp, model_path, model_size_mb)
                    VALUES (?, ?, ?, ?, ?)
                ''', (
                    training_run_id,
                    checkpoint_entry['timestep'],
                    checkpoint_entry['timestamp'],
                    checkpoint_entry['model_path'],
                    checkpoint_entry.get('model_size_mb')
                ))
            
            conn.commit()
            
            response_data = {
                'status': 'success',
                'message': 'Training data saved to database successfully',
                'training_run_id': training_run_id,
                'data_summary': {
                    'environment': data.get('environment', 'Unknown'),
                    'algorithm': data.get('algorithm', 'Unknown'),
                    'total_timesteps': training_summary.get('total_timesteps'),
                    'total_episodes': training_summary.get('total_episodes'),
                    'final_avg_reward': training_summary.get('final_avg_reward'),
                    'logs_count': len(data.get('training_logs', [])),
                    'checkpoints_count': len(data.get('checkpoints', []))
                }
            }
            
            return jsonify(response_data), 200
        
    except Exception as e:
        return jsonify({
            'error': f'Error processing training data: {str(e)}',
            'status': 'failed'
        }), 500

@app.route('/training-data', methods=['GET'])
def get_training_data():
    """Endpoint to retrieve all training runs with pagination"""
    try:
        page = request.args.get('page', 1, type=int)
        per_page = request.args.get('per_page', 10, type=int)
        offset = (page - 1) * per_page
        
        with get_db_connection() as conn:
            cursor = conn.cursor()
            
            # Get total count
            cursor.execute('SELECT COUNT(*) FROM training_runs')
            total = cursor.fetchone()[0]
            
            # Get paginated results
            cursor.execute('''
                SELECT tr.*, 
                       COUNT(DISTINCT tl.id) as logs_count,
                       COUNT(DISTINCT c.id) as checkpoints_count
                FROM training_runs tr
                LEFT JOIN training_logs tl ON tr.id = tl.training_run_id
                LEFT JOIN checkpoints c ON tr.id = c.training_run_id
                GROUP BY tr.id
                ORDER BY tr.received_at DESC
                LIMIT ? OFFSET ?
            ''', (per_page, offset))
            
            runs = cursor.fetchall()
            
            runs_data = []
            for run in runs:
                runs_data.append({
                    'id': run['id'],
                    'training_start_time': run['training_start_time'],
                    'training_end_time': run['training_end_time'],
                    'environment': run['environment'],
                    'algorithm': run['algorithm'],
                    'total_timesteps': run['total_timesteps'],
                    'total_episodes': run['total_episodes'],
                    'final_avg_reward': run['final_avg_reward'],
                    'best_reward': run['best_reward'],
                    'worst_reward': run['worst_reward'],
                    'reward_std': run['reward_std'],
                    'received_at': run['received_at'],
                    'logs_count': run['logs_count'],
                    'checkpoints_count': run['checkpoints_count']
                })
            
            pages = (total + per_page - 1) // per_page
            
            return jsonify({
                'status': 'success',
                'data': runs_data,
                'pagination': {
                    'page': page,
                    'per_page': per_page,
                    'total': total,
                    'pages': pages,
                    'has_next': page < pages,
                    'has_prev': page > 1
                }
            }), 200
        
    except Exception as e:
        return jsonify({
            'error': f'Error retrieving training data: {str(e)}',
            'status': 'failed'
        }), 500

@app.route('/training-data/<int:run_id>', methods=['GET'])
def get_training_run_details(run_id):
    """Get detailed information about a specific training run"""
    try:
        with get_db_connection() as conn:
            cursor = conn.cursor()
            
            # Get training run
            cursor.execute('SELECT * FROM training_runs WHERE id = ?', (run_id,))
            run = cursor.fetchone()
            
            if not run:
                return jsonify({
                    'error': 'Training run not found',
                    'status': 'failed'
                }), 404
            
            # Get logs
            cursor.execute('''
                SELECT timestep, timestamp, metrics 
                FROM training_logs 
                WHERE training_run_id = ? 
                ORDER BY timestep
            ''', (run_id,))
            logs_raw = cursor.fetchall()
            
            logs_data = []
            for log in logs_raw:
                logs_data.append({
                    'timestep': log['timestep'],
                    'timestamp': log['timestamp'],
                    'metrics': json.loads(log['metrics'])
                })
            
            # Get checkpoints
            cursor.execute('''
                SELECT timestep, timestamp, model_path, model_size_mb 
                FROM checkpoints 
                WHERE training_run_id = ? 
                ORDER BY timestep
            ''', (run_id,))
            checkpoints_raw = cursor.fetchall()
            
            checkpoints_data = []
            for checkpoint in checkpoints_raw:
                checkpoints_data.append({
                    'timestep': checkpoint['timestep'],
                    'timestamp': checkpoint['timestamp'],
                    'model_path': checkpoint['model_path'],
                    'model_size_mb': checkpoint['model_size_mb']
                })
            
            response_data = {
                'status': 'success',
                'data': {
                    'id': run['id'],
                    'training_start_time': run['training_start_time'],
                    'training_end_time': run['training_end_time'],
                    'environment': run['environment'],
                    'algorithm': run['algorithm'],
                    'hyperparameters': json.loads(run['hyperparameters']) if run['hyperparameters'] else {},
                    'training_summary': {
                        'total_timesteps': run['total_timesteps'],
                        'total_episodes': run['total_episodes'],
                        'final_avg_reward': run['final_avg_reward'],
                        'best_reward': run['best_reward'],
                        'worst_reward': run['worst_reward'],
                        'reward_std': run['reward_std']
                    },
                    'received_at': run['received_at'],
                    'training_logs': logs_data,
                    'checkpoints': checkpoints_data
                }
            }
            
            return jsonify(response_data), 200
        
    except Exception as e:
        return jsonify({
            'error': f'Error retrieving training run: {str(e)}',
            'status': 'failed'
        }), 500

@app.route('/training-data/latest', methods=['GET'])
def get_latest_training_data():
    """Endpoint to get the most recent training data"""
    try:
        with get_db_connection() as conn:
            cursor = conn.cursor()
            cursor.execute('SELECT id FROM training_runs ORDER BY received_at DESC LIMIT 1')
            result = cursor.fetchone()
            
            if not result:
                return jsonify({
                    'status': 'success',
                    'message': 'No training data available',
                    'data': None
                }), 200
            
            return get_training_run_details(result['id'])
        
    except Exception as e:
        return jsonify({
            'error': f'Error retrieving latest training data: {str(e)}',
            'status': 'failed'
        }), 500

@app.route('/training-data/<int:run_id>', methods=['DELETE'])
def delete_training_run(run_id):
    """Delete a specific training run and all related data"""
    try:
        with get_db_connection() as conn:
            cursor = conn.cursor()
            
            # Check if training run exists
            cursor.execute('SELECT id FROM training_runs WHERE id = ?', (run_id,))
            if not cursor.fetchone():
                return jsonify({
                    'error': 'Training run not found',
                    'status': 'failed'
                }), 404
            
            # Delete related records (foreign key constraints will handle this in a real setup)
            cursor.execute('DELETE FROM training_logs WHERE training_run_id = ?', (run_id,))
            cursor.execute('DELETE FROM checkpoints WHERE training_run_id = ?', (run_id,))
            cursor.execute('DELETE FROM training_runs WHERE id = ?', (run_id,))
            
            conn.commit()
            
            return jsonify({
                'status': 'success',
                'message': f'Training run {run_id} deleted successfully'
            }), 200
        
    except Exception as e:
        return jsonify({
            'error': f'Error deleting training run: {str(e)}',
            'status': 'failed'
        }), 500

@app.route('/health', methods=['GET'])
def health_check():
    """Health check endpoint"""
    try:
        # Test database connection
        with get_db_connection() as conn:
            cursor = conn.cursor()
            cursor.execute('SELECT 1')
            db_status = 'connected'
    except Exception as e:
        db_status = f'error: {str(e)}'
    
    return jsonify({
        'status': 'healthy',
        'timestamp': datetime.now().isoformat(),
        'service': 'pentrl backend',
        'database': db_status,
        'database_file': os.path.abspath(DB_PATH)
    }), 200

@app.route('/stats', methods=['GET'])
def get_stats():
    """Get database statistics"""
    try:
        with get_db_connection() as conn:
            cursor = conn.cursor()
            
            # Get total counts
            cursor.execute('SELECT COUNT(*) FROM training_runs')
            total_runs = cursor.fetchone()[0]
            
            cursor.execute('SELECT COUNT(*) FROM training_logs')
            total_logs = cursor.fetchone()[0]
            
            cursor.execute('SELECT COUNT(*) FROM checkpoints')
            total_checkpoints = cursor.fetchone()[0]
            
            # Get environment statistics
            cursor.execute('''
                SELECT environment, 
                       AVG(final_avg_reward) as avg_reward, 
                       COUNT(*) as run_count
                FROM training_runs 
                WHERE final_avg_reward IS NOT NULL
                GROUP BY environment
            ''')
            env_results = cursor.fetchall()
            
            environment_stats = []
            for row in env_results:
                environment_stats.append({
                    'environment': row['environment'],
                    'average_reward': float(row['avg_reward']) if row['avg_reward'] else 0,
                    'run_count': row['run_count']
                })
            
            return jsonify({
                'status': 'success',
                'stats': {
                    'total_training_runs': total_runs,
                    'total_training_logs': total_logs,
                    'total_checkpoints': total_checkpoints,
                    'environment_statistics': environment_stats,
                    'database_file_size_mb': round(os.path.getsize(DB_PATH) / (1024 * 1024), 2) if os.path.exists(DB_PATH) else 0
                }
            }), 200
        
    except Exception as e:
        return jsonify({
            'error': f'Error retrieving stats: {str(e)}',
            'status': 'failed'
        }), 500

@app.route('/reset-database', methods=['POST'])
def reset_database():
    """Reset the database (delete all data) - use with caution!"""
    try:
        with get_db_connection() as conn:
            cursor = conn.cursor()
            cursor.execute('DELETE FROM training_logs')
            cursor.execute('DELETE FROM checkpoints')
            cursor.execute('DELETE FROM training_runs')
            conn.commit()
        
        return jsonify({
            'status': 'success',
            'message': 'Database reset successfully - all data deleted'
        }), 200
        
    except Exception as e:
        return jsonify({
            'error': f'Error resetting database: {str(e)}',
            'status': 'failed'
        }), 500

@app.errorhandler(404)
def not_found(error):
    return jsonify({
        'error': 'Endpoint not found',
        'status': 'failed'
    }), 404

@app.errorhandler(500)
def internal_error(error):
    return jsonify({
        'error': 'Internal server error',
        'status': 'failed'
    }), 500

if __name__ == '__main__':
    print(f"Database file: {os.path.abspath(DB_PATH)}")
    app.run(debug=True, host='0.0.0.0', port=5000)