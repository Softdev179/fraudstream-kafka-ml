# ---- build stage: compile and package with Maven ----
FROM maven:3.9-eclipse-temurin-21 AS build
WORKDIR /src
COPY pom.xml .
RUN mvn -B -q dependency:go-offline
COPY src ./src
RUN mvn -B -q package -DskipTests

# ---- runtime stage: JRE only (ONNX Runtime needs glibc, so not Alpine) ----
FROM eclipse-temurin:21-jre
WORKDIR /app
RUN useradd --system --create-home app
COPY --from=build /src/target/fraud-scoring-service-*.jar app.jar
USER app
EXPOSE 8080
# Sized for a 512 MB free instance. ONNX Runtime allocates native (off-heap) memory, so the
# heap is kept small and fixed rather than a percentage of the container.
ENV JAVA_OPTS="-Xms128m -Xmx224m -XX:MaxMetaspaceSize=128m -Xss512k -XX:+UseSerialGC -XX:TieredStopAtLevel=1"
ENTRYPOINT ["sh", "-c", "exec java $JAVA_OPTS -jar app.jar"]
