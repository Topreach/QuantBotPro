"""Start the API server with proper path configuration."""
import sys
sys.path.insert(0, 'src')
sys.path.insert(0, '.')

from api.server import app
import uvicorn

if __name__ == '__main__':
    uvicorn.run(app, host='0.0.0.0', port=8000, log_level='debug')
