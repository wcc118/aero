# Port Registry

This document maintains a centralized registry of port assignments for services used in the Aero project and related applications.

## Project Services

| Service | Port | Protocol | Status | Description |
|---------|------|----------|--------|-------------|
| Gitea | 3000 | HTTP | Active | Git repository server |
| Panel Solver GUI | 9100 | HTTP | Reserved | Web-based GUI for panel method solver |

## Future Services

| Service | Port | Protocol | Status | Description |
|---------|------|----------|--------|-------------|
| (none yet) | | | | |

## Port Assignment Guidelines

1. **Document before use**: Any new service must be documented here before deployment
2. **Check before assigning**: Verify the port isn't already in use
3. **Use documented ports**: Only use ports listed in this file
4. **Report conflicts**: If a port conflict is discovered, update this registry

## Current Port Usage

### Port 3000 (Gitea)
- Running in Docker container `gitea`
- Access: `http://localhost:3000`
- Internal IP: `http://10.0.0.98:3000`

### Port 9100 (Panel Solver GUI)
- Reserved for web-based GUI
- Intended framework: Streamlit or Dash
- Access: Will be `http://localhost:9100`

## Docker Network

All services are deployed on Docker's default bridge network with static IP assignment.

## Future Considerations

- Consider using Docker Compose for service orchestration
- Consider implementing service discovery
- Monitor port usage as project scales

*Last updated: 2026-06-07*
