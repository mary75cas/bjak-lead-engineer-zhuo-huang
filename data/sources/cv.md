---
source_type: cv
title: Resume - Zhuo Huang
as_of: 2026-12-05
synthetic: false
redactions: email address, phone number, ZIP code and LinkedIn profile URL removed before committing; only city and state kept
---

# Zhuo Huang

## Summary

Zhuo Huang is based in Round Rock, TX. Contact details are redacted from this repository.

Senior full-stack developer with over 10 years of experience building customer-facing web applications and the distributed services behind them across cloud platforms, global e-commerce and professional design software, with deep expertise in Angular, React and Node.js. Serves as a technical anchor on product teams — settling component and service boundaries before code, running design and code reviews and translating vague requirements into contracts that let frontend and backend engineers move in parallel. Reasons about systems end to end, examining render paths, event ordering and query plans before tuning perceived speed, failure recovery and the maintainability of shared primitives other teams depend on.

## Experience

### Sr. Software Development Engineer - AWS

Sr. Software Development Engineer at AWS (Austin, TX), May 2022 – Present.

- Architected AWS Supply Chain microservices in Node.js, NestJS, and Python FastAPI, exposing versioned REST resources over TypeORM entities on Amazon Aurora PostgreSQL with idempotency keys neutralizing duplicate retries.
- Built an agentic AI exception assistant with Amazon Bedrock, LangGraph, and Python FastAPI, exposing inventory and shipment microservices as tool calls so planners resolved supply disruptions through natural-language workflows.
- Modeled normalized Aurora PostgreSQL schemas with versioned TypeORM and Alembic migrations, adding pgvector embedding tables with HNSW indexes that served retrieval-augmented generation (RAG) lookups for supplier-contract questions.
- Delivered the supply-chain operations console in Angular with standalone components, RxJS streams, and NgRx effects, rendering long-running job states and token-streamed LLM responses over Server-Sent Events in real time.
- Engineered a GraphQL aggregation layer with Apollo Server and DataLoader batching over downstream microservices, collapsing the chatty per-widget requests that had been overloading backend APIs from dense screens.
- Deployed Node.js services and Python asyncio Apache Kafka consumers onto Amazon EKS, tuning resource requests, horizontal pod autoscaling, and Helm updates so ingestion surges scaled out without OOM-killed restarts.
- Secured multi-tenant endpoints and agent tool calls with Passport.js, OAuth 2.0 scopes, JWT validation, least-privilege AWS IAM roles, and Bedrock Guardrails, closing cross-tenant reads and prompt-injection paths.
- Instrumented services and LLM agent runs with OpenTelemetry traces, LangSmith evaluations, Sentry, and Grafana over Amazon CloudWatch, isolating tail-latency spikes and hallucinated tool arguments before releases.
- Mentored engineers on RxJS subscription hygiene, NestJS module boundaries, Python typing with Pydantic, and prompt-evaluation reviews, cutting memory-leak, race-condition, and regression defects that previously reached production.

### Sr. Software Development Engineer - Amazon

Sr. Software Development Engineer at Amazon (Austin, TX), Oct 2016 – May 2022.

- Rebuilt Amazon Community Shopping storefront surfaces in React and Redux Toolkit, restructuring state around normalized entities so content-heavy browse interactions stopped triggering full-tree re-renders.
- Introduced a Node.js and Express backend-for-frontend layer aggregating downstream data with Redis caching, collapsing the sequential round-trips that delayed first meaningful paint on product pages.
- Implemented internal merchandising tooling for Amazon Exports in Angular with NgRx state, Reactive Forms validation, and Angular Material, retiring spreadsheet-driven catalog corrections operators could not audit.
- Decomposed a monolithic ordering service into Spring Boot microservices with Hibernate persistence on Oracle Database, isolating fulfillment failures that had previously taken down unrelated catalog operations.
- Shipped Python Django REST Framework services scoring shopper reviews with BERT-based sentiment models served on Amazon SageMaker endpoints, surfacing trustworthy community content ahead of low-quality posts in storefront ranking.
- Authored a shared component library with design tokens, Sass mixins, and Storybook, then moved builds to Vite with route-level code splitting, ending divergent UI implementations and oversized bundles.
- Accelerated product discovery with debounced Elasticsearch typeahead and AbortController cancellation backed by Python FastAPI query-rewriting services using spaCy entity extraction, ending out-of-order suggestion results during rapid keystroke input.
- Automated release verification in Jenkins pipelines running Jest, Jasmine, and Cypress journeys alongside JUnit and pytest service tests, blocking broken checkout flows before marketplace launch windows.
- Aligned frontend and service teams on versioned REST and GraphQL contracts documented in OpenAPI and reviewed each Agile/Scrum sprint, preventing payload changes from breaking released client applications.

### Software Engineer - Autodesk

Software Engineer at Autodesk (Singapore), Apr 2014 – Sep 2016.

- Developed in-product panel interfaces for AutoCAD using JavaScript, HTML5, and CSS3 inside embedded web views, replacing rigid native dialogs that were costly to iterate on between releases.
- Contributed core AutoCAD editing behavior in C++ with STL containers, restructuring object-management paths so multi-step drawing operations preserved undo integrity through long sessions.
- Improved panel responsiveness by batching DOM updates and debouncing resize handlers, removing the interface stalls that appeared while users manipulated large drawings.
- Assisted backward-compatibility work on drawing persistence, extending C++ serialization routines so legacy files loaded without data loss after core object-model changes shipped.
- Helped expand automated coverage with Jasmine specs, GoogleTest suites, and Python test-harness scripts in nightly CMake builds, surfacing defects earlier than manual verification cycles allowed.
- Investigated customer-reported stability defects using Chrome DevTools profiling and GDB breakpoints, isolating memory-growth patterns that destabilized sessions after repeated object edits.

## Education

### Master's Degree - National University of Singapore

Master's Degree in Computer Science at National University of Singapore, Aug 2013 – Aug 2015.

### Bachelor's Degree - National University of Singapore

Bachelor's Degree in Computer Science at National University of Singapore, Aug 2008 – Dec 2012.

## Professional skills

### Programming Languages

Programming Languages: TypeScript, JavaScript (ES2022), HTML5, CSS3, SQL, Java, Bash, Python, C++

### Frameworks & Libraries & Auth

Frameworks & Libraries & Auth: Angular, RxJS, NgRx, Angular Material, Reactive Forms, React, Next.js, Redux Toolkit, TanStack Query, Vue 3, Node.js, NestJS, Express, Socket.IO, TypeORM, Prisma, Sequelize, Storybook, Tailwind CSS, Sass, styled-components, Spring Boot, Hibernate, Apache Kafka, REST, GraphQL, Apollo Server, gRPC, JSON, WebSockets, OpenAPI/Swagger, OAuth 2.0, OpenID Connect, JWT, Passport.js, SAML

### Databases

Databases: PostgreSQL, Amazon Aurora PostgreSQL, MySQL, Oracle Database, MongoDB, Redis, Elasticsearch, Amazon DynamoDB, Amazon Redshift, Flyway

### Infrastructure & Containers

Infrastructure & Containers: Kubernetes, Amazon EKS, Docker, Helm, Terraform, AWS CDK, NGINX, Linux

### Cloud Platforms

Cloud Platforms: AWS, Amazon EC2, Amazon ECS, AWS Lambda, Amazon RDS, Amazon S3, Amazon SQS, Amazon SNS, Amazon EventBridge, Amazon API Gateway, AWS Step Functions, AWS IAM, AWS CloudFormation, Amazon CloudFront

### Build & Package Tools

Build & Package Tools: Vite, Webpack, esbuild, Angular CLI, Turborepo, Nx, pnpm, npm, Yarn, Maven, Gradle, JFrog Artifactory, CMake

### Testing & Code Quality

Testing & Code Quality: Jest, Vitest, Jasmine, Karma, React Testing Library, Cypress, Playwright, Supertest, Testcontainers, MSW, JUnit 5, Mockito, ESLint, Prettier, SonarQube, Lighthouse, axe-core, GoogleTest, GDB

### CI/CD & DevOps

CI/CD & DevOps: GitHub Actions, Jenkins, GitLab CI/CD, AWS CodePipeline, AWS CodeBuild, Argo CD, Git, GitHub, Bitbucket

### Monitoring & Observability

Monitoring & Observability: Sentry, Amazon CloudWatch, Grafana, Prometheus, OpenTelemetry, Datadog, AWS X-Ray, ELK Stack, Splunk
