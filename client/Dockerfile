FROM nginx:1.27-alpine

# remove the default placeholder page
RUN rm /etc/nginx/conf.d/default.conf

COPY nginx.conf /etc/nginx/conf.d/default.conf

EXPOSE 80

# nginx runs in the foreground by default in the official image
