# PIXELIQ frontend: production build served by unprivileged nginx, which also forwards the API to the backend.
#   docker build -t pixeliq-frontend frontend
FROM node:24-alpine AS build
WORKDIR /app
COPY package.json package-lock.json ./
RUN npm ci --no-audit --no-fund
COPY . .
# The same commands as `npm run build`.
RUN node node_modules/typescript/bin/tsc -b && node node_modules/vite/bin/vite.js build

FROM nginxinc/nginx-unprivileged:1.29-alpine
# Rendered by the image's entrypoint with envsubst into /etc/nginx/conf.d/default.conf.
COPY nginx/default.conf.template /etc/nginx/templates/default.conf.template
COPY --from=build /app/dist /usr/share/nginx/html
ENV PIXELIQ_BACKEND_URL=http://backend:8000 \
    PIXELIQ_PROXY_MAX_BODY=15424k     PIXELIQ_PROXY_MAX_BATCH_BODY=51264k \
    PIXELIQ_RATE_LIMIT=off PIXELIQ_RATE_LIMIT_RPM=30 PIXELIQ_RATE_LIMIT_BURST=10 \
    NGINX_ENVSUBST_FILTER=^PIXELIQ_
EXPOSE 8080
HEALTHCHECK --interval=10s --timeout=3s --start-period=5s --retries=3 \
    CMD ["wget", "-q", "-O", "/dev/null", "http://127.0.0.1:8080/nginx-health"]
