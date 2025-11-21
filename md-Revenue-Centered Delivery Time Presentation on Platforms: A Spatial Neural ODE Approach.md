# Revenue-Centered Delivery Time Presentation on Platforms: A Spatial Neural ODE Approach

Junyu Cao<sup>\*</sup>

McCombs School of Business, The University of Texas at Austin. junyu.cao@mccombs.utexas.edu

Yan Leng<sup>\*</sup>

McCombs School of Business, The University of Texas at Austin. yan.leng@mccombs.utexas.edu

Hao Wang<sup>\*</sup>

IEOR, University of California, Berkeley. haowang013@berkeley.edu

How can e-commerce platforms present predictive information to optimize revenue while managing uncertainty in dynamic predictions? Delivery time prediction is a prime example, where inaccuracies—whether early or late—impose asymmetric costs that affect customer satisfaction and platform profitability. This study formulates a new problem for optimal delivery time presentation, explicitly accounting for the penalties of early and late deliveries through a revenue-centered loss function. To tackle the unique challenges of sporadic and episodic orders on spatial networks in this problem, we propose the Strategic Spatial Neural Ordinary Differential Equation ( $S^2$ -ODE) model, which incorporates continuous-time dynamics on spatial networks. Using real-world data from RiRiShun Logistics (RRS), a leading home appliance delivery provider in China, we demonstrate that  $S^2$ -ODE reduces revenue losses by 38.9% to 75.4% compared to state-of-the-art benchmarks in dynamic prediction, yielding savings of \$0.41 to \$0.53 per order. Moreover, our revenue-centered loss function achieves an additional reduction in revenue losses by 36.6% to 82.2%, translating to savings of \$0.43 to \$1.00 per order. We analyze revenue impact of dynamic spatial network information and continuous-time modeling, highlighting their roles in mitigating revenue losses. This work contributes to the platform, design science, and transportation research by introducing a revenue-centered problem formulation that aligns predictive models with business objectives, moving beyond traditional error minimization. Moreover, our model advances deep learning and spatio-temporal prediction through network-based continuous-time modeling, enabling accurate and dynamic predictions for the irregular and sporadic observations typical of e-commerce platforms.

*Key words:* information presentation; deep learning; spatio-temporal learning; ordinary differential equations; delivery time prediction

## 1. Introduction

In the digital economy, platforms like e-commerce and food delivery face a critical challenge: presenting predictive information, such as estimated arrival times, in ways that balance inherent uncertainty while optimizing revenue and customer satisfaction. Delivery time prediction exemplifies

<sup>\*</sup> All authors contributed equally.

this challenge, as prediction errors are unavoidable and impose asymmetric costs: overestimating delivery times (resulting in early delivery) can deter time-sensitive customers, reducing revenue in competitive markets, while underestimating delivery times risks dissatisfaction, compensation claims, and lost future business (Cui et al. 2024). These asymmetries highlight the need for strategies when formulating the prediction problem that not only address prediction accuracy but also explicitly account for the financial and reputational costs of errors when formulating the prediction problem itself.

To maximize platform revenues under asymmetric costs, we formulate a novel problem that strategically optimizes the presentation of expected delivery times on e-commerce platforms. Unlike traditional accuracy-focused approaches, our model incorporates the asymmetric costs of early and late deliveries by calculating a critical quantile that balances these costs. This revenue-centered loss function allows platforms to tailor delivery time predictions to manage uncertainties and mitigate the financial impacts of these asymmetric losses, moving beyond conventional symmetrical loss functions (e.g., mean squared error) to achieve strategic revenue optimization.

Managing prediction problem on these platforms becomes even more complex due to the sporadic and unpredictable nature of user interactions. Platform customers often engage with platforms on irregular schedules (Yin et al. 2022). For instance, on e-commerce platforms, some orders are placed within close time intervals, while others are highly sporadic, resulting in variability in the predictive power of historical data based on the timing of interactions. This variability is further compounded by operational factors such as route efficiency, resource availability, and the timing of order processing, which can cause delivery times to fluctuate significantly. In our analysis of delivery data from RiRiShun Logistics (RRS), a leading provider in China’s home appliance delivery sector, we observe that orders for home appliances are particularly sporadic (Figure 1a), primarily due to the infrequent purchase of large, durable goods compared to consumable items. The irregular pattern of order placements introduces significant variability in delivery times (Figure 1b), making it challenging to understand and model historical order dependencies.

To address the challenges posed by sporadic and irregular order patterns and the complexities of network information, we introduce the Strategic Spatial Neural Ordinary Differential Equation ( $S^2$ -ODE), a framework that integrates spatial network structures with continuous-time dynamics. The spatial component of our model captures macro-level logistics networks, modeling how delivery centers influence one another and how their locations and connections make them susceptible to disruptions. From a temporal perspective, our model employs continuous-time predictions to effectively capture the sporadic temporal patterns in spatial dynamics. Unlike discrete-time approaches, such as recurrent neural networks commonly used in Information Systems (IS) and business research to model platform behaviors (Wang et al. 2023, 2022, Song et al. 2024), our

model leverages continuous dynamics to account for time intervals between observations, dynamically modeling how the predicted time of a prior order influences subsequent orders. Moreover, S<sup>2</sup>-ODE captures the time-dependent impact of delays in neighboring centers by modeling the decaying influence of such delays over time within a spatial network, providing a more accurate representation of delivery dynamics.

We evaluate the performance of S<sup>2</sup>-ODE using real-world data from the RRS platform, comparing it to established methods in spatio-temporal and delivery time prediction. Our model outperforms leading machine and advanced deep learning (DL) techniques for delivery time forecasting (Salari et al. 2022, de Araujo and Etemad 2021, Zhang et al. 2023), as well as two widely-used methods for temporal predictions (Kipf et al. 2018, Huang et al. 2021). Specifically, S<sup>2</sup>-ODE reduces revenue loss by 38.9% (\$0.27 less loss per order), 57.6% (\$0.44 less loss per order), and 75.4% (\$0.53 less loss per order) compared to the best benchmarks from July to September in 2019.

This study provides new empirical insights into the revenue impact of key model design choices and data components in delivery time predictions. A central contribution is the development of an asymmetric revenue-centered objective function, which explicitly accounts for the differing costs of early and late deliveries. We demonstrate that conventional symmetric loss functions, such as mean-squared error, lead to significantly higher revenue losses—ranging from 61.18% to 141.48% (equivalent to \$0.43 to \$1.00 per order)—compared to our proposed S<sup>2</sup>-ODE model. Additionally, we highlight the importance of integrating network and dynamic data into predictive models. Incorporating network data reduces revenue losses by 3.06% to 6.92% (\$0.03 to \$0.05 per order), while leveraging dynamic temporal information proves even more critical, yielding reductions of 14.56% to 37.48% (\$0.10 to \$0.29 per order). Excluding the continuous-time component or failing to differentiate between origin and destination centers results in substantial revenue losses, emphasizing the critical role of these design choices in optimizing prediction accuracy and financial outcomes.

Our study makes three key contributions. First, we contribute to the platform, IS, and DL literature by addressing a critical challenge in managing dynamic predictions: determining optimal delivery time estimates that account for the asymmetric costs of early and late deliveries. By framing this as a revenue-centered optimization problem, we offer practical solutions that move beyond conventional symmetric loss functions, such as mean-squared error, which fail to capture the financial and reputational impacts of prediction errors. This formulation emphasizes the importance of aligning predictive objectives with business realities, providing actionable insights for platforms to strategically present information that balances customer satisfaction and revenue.

Second, we contribute to the dynamic and spatiotemporal prediction literature by introducing a model that integrates continuous-time dynamics within spatial networks. The S<sup>2</sup>-ODE is specifically designed to address the challenges posed by sporadic and episodic observations on platforms,

effectively capturing the temporal evolution of delivery systems. By leveraging continuous-time modeling, it surpasses traditional discrete-time approaches in representing irregular temporal patterns and spatial dependencies. Moreover, S<sup>2</sup>-ODE is versatile and can be applied to other dynamic prediction problems where irregular temporal patterns and network interactions are critical, such as consumer social interactions on platforms. To the best of our knowledge, this is the first DL model in platforms and transportation research to incorporate continuous-time prediction within spatial networks.

Third, our study provides valuable insights into the importance of incorporating asymmetric costs for platforms and socio-technical systems. Addressing the unequal costs of early and late deliveries significantly reduces revenue losses, outperforming conventional symmetric loss functions like mean-squared error, which increase losses by up to 141.48%. By integrating dynamic temporal, spatial, and network-based data, our approach further minimizes losses—dynamic information reduces losses by up to 37.48% (\$0.29 per order), while network data achieves reductions of up to 6.92% (\$0.05 per order). Our findings also highlight notable spatial disparities in revenue losses across delivery networks in China. Southern and inland regions face higher losses due to logistical inefficiencies, while coastal and northern regions benefit from operational advantages, leading to lower losses. These results underscore the importance of accounting for regional variations and integrating diverse data sources to enhance platform decision-making and operational resilience.

The remainder of this paper is organized as follows: Section 2 reviews the relevant literature. Section 3 introduces our problem formulation and presents the architecture of S<sup>2</sup>-ODE. In Section 4, we evaluate the performance of our method and analyze the revenue impact of added data sources and model components. Finally, Section 5 concludes.

## 2. Related Work

Our paper contributes to the service time prediction literature, as well as the design science literature in IS that develops new Graph Neural Networks (GNNs) and deep learning (DL) more broadly in diverse domains.

### 2.1. Graph Neural Networks and Deep Learning

DL methods have been adopted across diverse problem domains with highly competitive performance. The efficacy has been demonstrated in various fields such as recommender systems (Li and Tuzhilin 2024, Unger et al. 2021, Leng et al. 2024, Li et al. 2023, Bauman and Tuzhilin 2022, Bauman et al. 2024), customer and data acquisition (Song et al. 2024, Wang et al. 2024), assortment planning (Gabel and Timoshenko 2022), demand estimation (Adam et al. 2023, Chen et al. 2023a, Zhang et al. 2024b), consumer behavior predictions (?Ma et al. 2024, Macha et al. 2024, Sun et al. 2022, Yang et al. 2023), newsvendor problems (Han et al. 2023), and healthcare (Zhang

Samples of Route Chongqing-Chongqing

06/12 07:00:00 - 06/12 12:00:00

06/14 12:00:00 - 06/14 17:00:00

06/15 17:00:00 - 06/15 22:00:00

1st hour 2nd hour 3rd hour 4th hour 5th hour 6th hour

Order placed time

(a) Placed time

6

06/12 07:00:00 - 06/12 12:00:00

06/14 12:00:00 - 06/14 17:00:00

06/15 17:00:00 - 06/15 22:00:00

Order delivery time (days)

1st hour 2nd hour 3rd hour 4th hour 5th hour

Order placed time

(b) Delivery time

![](_page_4_Figure_1.jpeg)

Figure 1 Irregular orders and within-day variations. Figure (a) displays the order placement times for home appliances across different hours of the day. Each color represents a different date and time range, indicating that data was collected over multiple days and at various times. Figure (b) presents the delivery time for orders placed at different hours of day.

et al. 2024a, Xie et al. 2021). We refer the reader to Samtani et al. (2023) for a review of DL in IS research.

Our framework is designed based on GNNs integrated with Ordinary Differential Equations (ODE). GNNs, as reviewed by Bronstein et al. (2021) and Zhou et al. (2020), provide a valuable mechanism for modeling interdependencies in network systems. These networks operate directly on graph-structured data, iterating to update each node’s hidden state by aggregating the features of its neighbors.

GNNs have been widely applied to different problems. For example, Tian et al. (2022) uses GNNs to learn dynamic stock graphs to incorporate temporal and graph attention mechanisms. Aligned with our research focus on transportation systems, Kim et al. (2024) designs a learning-based separation heuristic algorithm with a GNN to solve vehicle routing problems. Yu et al. (2017) proposes a spatio-temporal graph convolutional network, which is a deep-learning framework based on a graph structure to solve the time series prediction problem in the traffic domain. Wang et al. (2022) presents a deep learning model for urban mobility prediction, forecasting passenger flows between city regions using an origin-destination matrix.

While the above-mentioned studies have concentrated on discrete-time systems, Huang et al. (2020) and Huang et al. (2021) have focused on general continuous system dynamics, particularly generic interacting systems without adjusting to domain-specific characteristics. Closely related to our work, Zhou et al. (2021) and Fang et al. (2021) study a traffic flow prediction problem using neural ODEs. Unlike DNNs used in time series modeling, such as Recurrent Neural Networks (RNNs), which require observations at discrete times, the neural-ODE-based model can handle

data collected at arbitrary times. In this work, we adopt a neural-ODE-based approach to deal with continuous spatial-temporal dynamics.

Our work stands apart from prior studies in three key ways. First, we move beyond the conventional focus on prediction accuracy to address the strategic presentation of delivery times under asymmetric costs of early and late deliveries. Rather than solely minimizing prediction error, our objective is to reduce revenue losses by aligning delivery time estimates with the platform’s financial and operational goals. Second, our model introduces a novel approach to continuous-time prediction, effectively accommodating the sporadic and irregular nature of user interactions while capturing complex intertemporal dynamics. By modeling time as a continuous variable, we address limitations of discrete-time methods in representing sporadic events and irregular observation intervals. Third, we highlight the critical role of spatial network information in understanding macro-level logistics structures. Our approach models the interdependencies between delivery centers, capturing how disruptions and delays propagate across the network. This enables a more holistic representation of temporal and spatial dynamics, enhancing both the accuracy and utility of delivery time predictions.

### 2.2. Delivery Time Prediction on E-Commerce Platforms

Our paper contributes to the literature on delivery time prediction for e-commerce platforms by introducing machine learning methodologies designed to handle continuous-time prediction with irregular patterns of customer interactions. Closely related to our paper, some studies focus on the specific context of predicting the delivery time. For example, de Araujo and Etemad (2021) investigates the application of deep learning (specifically, convolutional neural networks) to address a real-world last-mile parcel delivery time prediction problem. Their method adopts an origin-destination (OD) formulation, where only the start and end delivery points are provided, without detailed route information. In contrast, our framework incorporates detailed information about the delivery network. Salari et al. (2022) applies and extends tree-based models to generate distributional forecasts to predict the distribution of order delivery time and set promised delivery time to customers in a cost-effective way. Wu and Wu (2019) proposes a spatial-temporal sequential neural network model that considers multiple factors including the sequence of the latest route, the regularity of the delivery pattern, and the sequence of packages to be delivered. More recently, Zhang et al. (2023) presents a heterogeneous hypergraph neural network, where hyperedges represent orders and nodes represent order attributes for estimating package arrival time. This approach can better capture the high-order interactions within orders and attributes and better exploit the graph-structured knowledge. Other studies that leverage machine learning techniques to enhance delivery time predictions (Chen et al. 2023b, Ruan et al. 2022, Li et al. 2021).

While the aforementioned works focus on achieving the most accurate predictions of service time, our approach takes a revenue-centered perspective, strategically displaying delivery times to minimize revenue loss. Furthermore, none of the aforementioned works have studied the continuous dynamical systems in delivery time, despite strong indications of nonstationarity and sporadic patterns in the real data, such as that from RRS (as demonstrated in Figure 1).

## 3. Strategic Spatial Neural Ordinary Differential Equation

In this section, we present our problem setup in Section 3.1 and introduce the architecture of S<sup>2</sup>-ODE in Section 3.2, which comprises three main steps: (1) constructing dynamic and static graphs (Section 3.3), (2) encoding the initial states of delivery centers and routes (Section 3.4), and (3) using an ODE-based generative model and decoder to predict order delivery times (Section 3.5).

### 3.1. Problem Setup: Strategic Information Presentation on E-Commerce Platforms

We formulate an optimization problem for the presentation of expected delivery times on e-commerce platforms. Our model is motivated by the operations of RRS logistics in China, which have developed a standardized and intelligent logistics platform (Guo et al. 2021).

The system is modeled as a dynamic network in a continuous-time setting, comprising  $N$  distribution centers and  $K$  orders. Each center can function as either the origin or the destination center, so the network underlying this dynamical system is directional. Our input includes dynamic features of the centers and the weights, which are the delivery time of each route that depict the interactions between each pair of centers that vary over time.

Delivery time prediction is a fundamental problem for all e-commerce platforms. Presenting information based solely on accuracy is not always optimal, especially when the consequences of overestimation and underestimation are asymmetrical. In such cases, an asymmetric loss function is more appropriate, allowing for the strategic adjustment of information revealed to customers to minimize overall costs. Strategic information revelation is particularly relevant in scenarios where the stakes of being too early or too late differ significantly, such as in delivery time predictions.

The delivery time of the order  $k$  placed at time  $t$  that will be delivered from origin  $i$  to destination  $j$ , denoted by  $Y_{k,j\rightarrow i}^t$ , is highly uncertain<sup>1</sup>. When the customer places the order, the platform provides an expected delivery time  $\hat{y}_{k,j\rightarrow i}^t$  to the user. Suppose the true delivery time is  $y_{k,j\rightarrow i}^t$ . If  $\hat{y}_{k,j\rightarrow i}^t\ge y_{k,j\rightarrow i}^t$ , meaning there is a delay in delivery, a cost of  $c_d(\hat{y}_{k,j\rightarrow i}^t-y_{k,j\rightarrow i}^t)$  is incurred, which reflects a decrease in customer retention rates, an increase in return rates, and negatively impacts revenue (Cui et al. 2024). Conversely, if the unexpected time is less than the actual time, implying

<sup>1</sup> We use capital letters to represent random variables.

an early arrival,  $\hat{y}_{k,j\rightarrow i}^t\le y_{k,j\rightarrow i}^t$ , the platform faces a potential revenue loss  $c_e(y_{k,j\rightarrow i}^t-\hat{y}_{k,j\rightarrow i}^t)$  because the promise of later delivery could have decreased profits in a competitive market<sup>2</sup>.

Given these considerations, an e-commerce platform must carefully optimize the estimated delivery time it reveals to the customer for each order  $k$ . The objective is to determine the *optimal* expected delivery time  $\hat{y}_{k,j\rightarrow i}^t$  that should be presented to the user. Therefore, we consider the optimization problem for each order  $k$ :

$$\min_{\hat{y}_{k,j\rightarrow i}^t}\mathbb{E}\left[c_d(\hat{y}_{k,j\rightarrow i}^t-Y_{k,j\rightarrow i}^t)^++c_e(Y_{k,j\rightarrow i}^t-\hat{y}_{k,j\rightarrow i}^t)^+\right].$$
 (1)

This model accounts for the asymmetric costs associated with being too early or too late, which share the same structure as the newsvendor problem<sup>3</sup> (Qin et al. 2011).

Recent studies have applied machine learning techniques to tackle the data-driven newsvendor problem to determine the optimal inventory level (Levi et al. 2007, Ban and Rudin 2019, Feng et al. 2023, Levi et al. 2015). For instance, Han et al. (2023) approaches this problem using a one-step, distribution-free, nonparametric deep neural network (DNN) method. In our work, however, we examine this optimization challenge in a distinct context: predicting delivery times within a delivery network. This context necessitates accounting for network-specific information—particularly, how nodes within the network influence one another. In addition, given the typically sporadic and episodic nature of online orders, where delivery times need to be displayed immediately upon order placement, a continuous-time framework is essential for accurate modeling. While existing newsvendor approaches cannot effectively handle complex, high-dimensional network information, our method leverages dynamic spatial network data within a continuous-time modeling framework. This approach captures location-based dependencies, enhancing decision-making by accounting for interactions across the network.

The optimal disclosure strategy does not necessarily involve providing the most accurate prediction in terms of minimizing squared error. Instead, the platform should present the delivery time that corresponds to the critical quantile  $\alpha=c_e/(c_d+c_e)$ . When  $c_d=c_e$ , presenting the most accurate prediction on the delivery time becomes an optimal strategy. For example, if the cost of a delay is significantly higher than the potential revenue loss from early delivery, the platform should strategically display a longer delivery time compared with the expected delivery time. Conversely, if the potential revenue loss from early delivery outweighs the delay cost, the platform should present

<sup>2</sup> The costs associated with early and late delivery differ across businesses and can typically be estimated using methods such as the difference-in-differences identification strategy (Cui et al. 2024).

<sup>3</sup> The newsvendor problem determines the optimal order quantity that maximizes expected profit or minimizes expected costs with uncertain demand. In that context,  $c_d$  is the overstock cost and  $c_e$  is the understock cost;  $Y$  is the observed demand. The decision-maker needs to determine the optimal inventory level  $y$  to minimize the expected cost.

a more optimistic prediction. As such, Equation (1) maximizes the platform’s expected revenue through optimal information disclosure.

Figure 1 demonstrates the highly irregular nature of time intervals between consecutive orders for the home appliances market. This episodic order placement is a common phenomenon observed across various online platforms, including major e-commerce sites like Amazon and JD.COM, as well as digital marketplaces such as video game platforms. These platforms often experience sporadic and unpredictable order or consumption patterns. For instance, on digital platforms, the consumption of digital content can be significantly influenced by relevant real-world events due to the virtual nature of the content, so the consumption activities often occur at irregular time intervals (Yin et al. 2022). We introduce the preliminary concepts about Ordinary Differential Equations (ODEs) in Appendix B, which serve as the building blocks to model the temporal dependencies in the order delivery time of the logistics systems.

### 3.2. Architecture of S2-ODE

Our framework, named Strategic Spatial Neural Ordinary Differential Equation (S<sup>2</sup>-ODE), builds upon first-order ODEs, which describe the state evolution for a set of latent dependent variables over continuous time. An ODE typically associates each object with a latent variable and the trajectories of each object over time. We define the ODE of the delivery center on the delivery route graph  $\mathcal{G}$  because neighboring centers can affect each other’s delivery time. For example, if there is a delay in neighboring centers due to bad weather, it may result in a delay for the focal center. Graph-ODE can effectively capture how historical observations on the focal and neighboring centers affect the current observation.

Next, we formally introduce our model, which is designed to capture the dynamic and spatial complexities of delivery systems using a continuous multi-center framework with evolving interaction graphs. The architecture flow is illustrated in Figure 2 and proceeds as follows. The process begins with inputting features of distribution centers (DCs), inverse distance, and delivery time between DCs. Temporal graphs are then constructed to capture the relationships between DCs over time. The initial state of the DCs and routes is generated using GNN and temporal self-attention mechanisms, followed by solving ODEs to model the dynamics of DCs and routes. The dynamics, along with extra features of the orders, are combined to predict the delivery time, resulting in the final output, that is, the optimal presentation of the delivery time of the orders.

The generative framework underpinning this architecture is built upon a variational auto-encoder and consists of three jointly trained components, as shown in Figure 3:

- An encoder with parameter  $\theta$  that infers the latent initial states for the origin distribution center and destination distribution center, considering the historical average delivery time;
Inputs: features of DCs and orders, temporal graphs whose edges are inverse distance and delivery time between DCs

Implement GNN + temporal self-attention to generate initial stateof DCs and routes

Solve ODEs to generate dynamics of DCs and routes

Combine the dynamics of DCs, routes and extra features of orders to predict the delivery time of orders

Output: prediction of delivery time

![](_page_9_Figure_1.jpeg)

Figure 2 Simplified architecture flow.

- A generative model characterized by three coupled ODE functions for (1) origin center dynamics, (2) destination center dynamics, and (3) inter-center relationships respectively, with the goal of learning the latent dynamics of the delivery system;
- A decoder equipped with parameter  $\phi$  generates the order-level delivery time based on the decoding likelihood determined by the latent states of time  $t$ .

### 3.3. Step 1: The Construction of Dynamic and Static Graphs

We first construct three types of graphs containing different information sources: dynamic graphs of delivery routes, static graphs between destination centers, and static graphs between origin centers, which are denoted by  $\mathcal{G}^D$ ,  $\mathcal{G}^{S\text{Des}}$ , and  $\mathcal{G}^{S\text{Ori}}$ , respectively. Here, the superscript  $D$  stands for *dynamic* while  $S$ . stands for *static*; Ori stands for origination center while Des stands for destination center.

For the dynamic graph, we define the snapshots of the average delivery time among the distribution centers graph as  $\mathcal{G}^D=\{\mathcal{G}^{1,D},\mathcal{G}^{2,D},\dots,\mathcal{G}^{T,D}\}$ . Each  $\mathcal{G}^{t,D}=(\mathcal{V},\mathcal{E}^{t,D})$  corresponds to the interaction graph arriving at time  $t$ , where  $\mathcal{V}$  denotes the set of  $N$  distribution centers and  $\mathcal{E}^{t,D}$  represents the set of edges that exist if and only if there is a delivery route at time  $t$ . We let  $A^{t,D}$  denote the weighted adjacency matrix of graph  $\mathcal{G}^{t,D}$ , where the corresponding  $(j,i)$  entry is the average delivery time from origin  $j$  to destination  $i$  arriving at time  $t$ , denoted as  $w_{j(t)\rightarrow i(t)}^D\in\mathbb{R}$ . Note that the edges are asymmetric: the average delivery times differ depending on which node is the origin and which is the destination.

For static graphs  $\mathcal{G}^{S\chi}=(\mathcal{V},\mathcal{E}^{S\chi})$  where  $\chi\in\{\text{Ori},\text{Des}\}$ , the edge belongs to  $\mathcal{E}^{S\chi}$  if and only if the distance between centers within type- $\chi$  centers is below a specified threshold (e.g., 300 km). We use  $A^{S\chi}$  to denote the weighted adjacency matrix of  $\mathcal{G}^{S\chi}$ . The entries of each matrix, represented by  $w_{j\rightarrow i}^{S\chi}\in\mathbb{R}$ , are the inverse distance between center  $j$  and  $i$  with type- $\chi$  centers.

### 3.4. Step 2: Encoder for Initial States of the Delivery Centers and Delivery Routes

Let  $\mathcal{X}=\{X^1,\dots,X^T\}$  denote features of centers at time  $1\le t\le T$ , which is the delay rate of orders and the total number of orders processed during the past 24 hours in our context. Given the snapshots of the graph among objects  $\mathcal{G}$ , the encoder firstly computes a posterior distribution of latent initial states for each center:  $q_\phi(z_i^{0,\chi}|\mathcal{G}),\chi\in\{\text{Ori},\text{Des}\}$ , from which the initial state for center  $i$ , denoted as  $z_i^{0,\chi}$ , is sampled. These latent initial states,  $z_i^{0,\chi}$ , capture the essential characteristics

**Model Inputs**

 $x_{i(t)}$ : Center features

 $w_{i(t)\rightarrow j(t)}^X$ : Delivery time (inverse distance)

**Step 1: Construction of temporal graph**

 $x_{i(t)}$ ,  $x_{j(t)}$ ,  $x_{k(t)}$  shown over times  $t_1$  to  $t_6$ . Weights shown include  $w_{i(t_2)\rightarrow i(t_4)}^X$ ,  $w_{j(t_3)\rightarrow k(t_5)}^X$ ,  $w_{k(t_5)\rightarrow k(t_6)}^X$ .

**Step 2: Learn initial latent states of routes and centers**

GTrans, ReLU, GTrans, ReLU blocks process features. Temporal Encoder outputs:  $h_{i(t_4)}^X$ ,  $h_{j(t_5)}^X$ ,  $h_{k(t_6)}^X$ .

Route features  $z_{i\rightarrow j}^{0, Ori-Des}$ ,  $z_{k\rightarrow j}^{0, Ori-Des}$  input to  $f_2$ , outputting  $z_i^{0, Ori}$ ,  $z_j^{0, Des}$ ,  $z_k^{0, Ori}$ .

Sampling ( $q_\phi$ ) produces latent states:  $(\mu_i^X, \sigma_i^X)$ ,  $(\mu_j^X, \sigma_j^X)$ ,  $(\mu_k^X, \sigma_k^X)$ .

**Encoder**

**Step 3: Forecast delivery time**

ODE Solver inputs:  $z_i^{t, Or}$ ,  $z_j^{t, De}$ ,  $z_k^{t, Or}$ .

Generative Model: Evolved States (shown evolving over  $t_7$  to  $t_{10}$ ):  $z_{i\rightarrow j}^{t, Or}$  and  $z_{k\rightarrow j}^{t, Or}$ . The final aggregated state vector input to the decoder  $f_6$  is  $\xi_{k,i}$ .

Decoder function:  $f_6$ .

**Generative Model Decoder**

**Model Output:**

 $\hat{y}_{k,i\rightarrow j}^t$ : Prediction of delivery time

![](_page_10_Figure_2.jpeg)

Figure 3 Framework architecture.and historical context of each center, providing the model of each center's starting point in the dynamic system. In this context, “initial states” refer to the initial conditions of the delivery centers' dynamics. These states are important as they capture the foundational characteristics

and operational baselines from which each distribution center commences its activities within the network.

The encoder’s design acknowledges the intrinsic coupling and mutual dependencies prevalent among distribution centers, which are manifested through directed weighted edges within graph  $\mathcal{G}$ . We compute the probability distributions of the delivery time for all distribution centers simultaneously in the encoder by considering both their trajectories and the dynamic graph among them. Based on the latent initial states for all nodes, the model proceeds to generate the latent initial states for edges, utilizing the previously inferred node initial states as a foundation. This methodology leverages the complex spatio-temporal interdependencies of these systems by constructing a temporal graph to effectively encode these patterns, rather than relying on RNNs to independently encode temporal patterns for each entity (de Araujo and Etemad 2021).

In dynamic graphs, we first model how a directed temporal edge affects the focal center’s latent representation in Eqn. (2). This step preserves the autoregressive nature of each delivery center because the historical states of a center may affect its future states. (see Figure E2 in Appendix E.1 as an example). We use  $h_{j(t)}^{\chi,l}\in\mathbb{R}^d$  to represent the latent representations of  $j$  with type- $\chi$  at timestamp  $t$  for layer  $l$  where  $\chi\in\{\text{Des},\text{Ori}\}$ . A transformer is used to add positional encoding to the focal node at timestamp  $t$ . Following this, we apply a nonlinear transformation on top of the linear transformation of the focal center to generate the time-dependent message. To start,  $h_{j(t)}^{\text{Des},1}$  is the latent embedding in the first layer of  $j$  and is a linear transformation of the input data  $X_j^t$ , which is the  $j$ ’s row of  $X^t$ . We define the nonlinear transformation specifying how the delivery center evolves from  $h_{i(t)}^{\chi,l-1}$  to  $\hat{h}_{i(t)}^{\chi,l-1}$  with respect to the temporal gap  $\Delta t=t-t'$ :

$$\hat{h}_{i(t)}^{\chi,l-1}=\sigma\left(\mathbf{W}_1\left[h_{i(t)}^{\chi,l-1}||\Delta t\right]\right)+TE(\Delta t),\text{ for }\chi\in\{\text{Des},\text{Ori}\},$$
 (2)

where  $\mathbf{W}_1\in\mathbb{R}^{d\times(d+1)}$  the parameter learned from the deep learning layer and  $\sigma(\cdot)$  is a nonlinear transformation function. Here,  $TE(\Delta t)_{2i}=\sin\left(\Delta t/10000^{2i/d}\right)$  and  $TE(\Delta t)_{2i+1}=\cos\left(\Delta t/10000^{2i/d}\right)$ . Sinusoidal and cosine functions are utilized for temporal encoding to capture the cyclical and periodic nature of delivery time within the dynamic delivery network. This choice is motivated by the inherent periodicity, making them ideally suited for modeling systems that exhibit recurrent behaviors over time, a characteristic often observed in logistical and delivery operations. Furthermore, the continuous differentiability of sinusoidal and cosine functions facilitates efficient optimization during model training. Their ability to encode time in a continuous manner, rather than discrete, allows for the representation of temporal dynamics, preserving the temporal order and duration between events without imposing fixed time steps. Sinusoidal and cosine functions for temporal encoding have been shown to be effective in various fields such as

signal processing and neural network design, enhancing models’ ability to process long sequences and encode frequency details effectively (Huang et al. 2020, Russ 2006).

We next discuss how temporal edges influence the latent representation of a focal center. The spatial dependencies between distribution centers are quantified by incorporating the average delivery time from the previous time step,  $t$ , into the attention scores. This design choice is motivated by the rationale that the proximity in delivery time between two centers significantly influences their importance in the prediction of latent states and, by extension, the future delivery time of a focal center. Specifically, a shorter average delivery time between two distribution centers increases the weight or importance assigned to these centers in the predictive modeling process. This is because shorter delivery time are indicative of a stronger spatial relationship or dependency, which is a critical factor in accurately forecasting the latent states and subsequent delivery times.

To learn a representation for each distribution center within the directed dynamical delivery system, we propose an attention-based spatial-temporal GNN that attends over “neighbors” of a node. In  $\mathcal{G}^{S_{\text{Ori}}}$  and  $\mathcal{G}^{S_{\text{Des}}}$ , neighbors are defined as those origin/destination distribution centers that are within a distance of no more than a threshold (e.g., 300km). The importance is represented as  $e_{j(t)\rightarrow i(t)}^{S_{\text{Ori}},l}$  as follows:

$$e_{j(t)\rightarrow i(t)}^{S_{\text{Ori}},l}=(\mathbf{b}^{S_{\text{Ori}}})^T\text{LeakyReLU}\left(\mathbf{W}_2^{S_{\text{Ori}}}\left[\hat{h}_{j(t)}^{S_{\text{Ori}},l-1}||\hat{h}_{i(t)}^{S_{\text{Ori}},l-1}\right]+\mathbf{W}_3^{S_{\text{Ori}}}w_{j\rightarrow i}^{S_{\text{Ori}}}\right)$$
 (3)

$$\alpha_{j(t)\rightarrow i(t)}^{S_{\text{Ori}},l}=\text{softmax}_i\left(e_{j(t)\rightarrow i(t)}^{S_{\text{Ori}},l}\right).$$
 (4)

The attention score is computed by the scores based on the representation of the origin ( $\hat{h}_{j(t)}^{S_{\text{Ori}},l-1}$ ). This attention function is tuned according to two types of attention layers, including the original static layer (Vaswani et al. 2017) and a dynamical and more expressive attention system (Brody et al. 2022).<sup>4</sup> To ensure proper normalization of these attention scores across all neighbors of a given center  $i$ , we employ a softmax function. The softmax operation ensures that the attention scores,  $\alpha_{j(t)\rightarrow i(t)}^{S_{\text{Ori}},l}$ , across all neighbors, sum up to 1, thus providing a probabilistic interpretation of the neighbors’ influence on the focal center. The softmax function is applied in Eqn. (4).

Similarly, in  $\mathcal{G}^D$ , in addition to the destination centers that are within a distance of no more than a threshold, neighbors include distribution centers connected by a delivery route. Since certain centers have more predictive power than others for a focal center, the attention mechanism aims to learn the importance of these relationships. Here  $e_{j(t)\rightarrow i(t)}^{D,l}$  denotes the encoded influence of the delivery time between centers  $j$  and  $i$  from the attention score calculated in Eqn. (6):

$$\alpha_{j(t)\rightarrow i(t)}^{S_{\text{Des}},l}=\text{softmax}_j\left((\mathbf{b}^{S_{\text{Des}}})^T\text{LeakyReLU}\left(\mathbf{W}_2^{S_{\text{Des}}}\left[\hat{h}_{j(t)}^{S_{\text{Des}},l-1}||\hat{h}_{i(t)}^{S_{\text{Des}},l-1}\right]+\mathbf{W}_3^{S_{\text{Des}}}w_{j\rightarrow i}^{S_{\text{Des}}}\right)\right),$$
 (5)

$$\alpha_{j(t)\rightarrow i(t)}^{D,l}=\text{softmax}_i\left((\mathbf{b}^D)^T\text{LeakyReLU}\left(\mathbf{W}_2^D\left[\hat{h}_{j(t)}^{D,l-1}||\hat{h}_{i(t)}^{D,l-1}\right]+\mathbf{W}_3^Dw_{j(t)\rightarrow i(t)}^D\right)\right),$$
 (6)

<sup>4</sup> This mechanism is more expressive because it addresses the limitation of traditional attention: the ranking of attention coefficients is shared across all nodes in the graph and is not conditioned on the focal node.

where  $\mathbf{b}^D, \mathbf{b}^{S\chi} \in \mathbb{R}^d$ ;  $\cdot\|\cdot$  denotes the concatenation of two vectors;  $\mathbf{W}_2^D$ ,  $\mathbf{W}_3^D$ ,  $\mathbf{W}_2^{S\chi}$  and  $\mathbf{W}_3^{S\chi}$  are unknown parameters; LeakyReLU( $\cdot$ ) is a monotonic nonlinear transformation.

Once obtaining the attention score, we further calculate the latent representation of node  $i$  for layer  $l$ , using representations of not only the focal node  $i$  (Eqn. (2)) but also those of neighboring nodes in layer  $l-1$ :

$$h_{i(t)}^{\text{Des},l}=h_{i(t)}^{\text{Des},l-1}+\sigma\left(\sum_{j(t)\in\mathcal{N}_{i(t)}}\mathbf{W}_6\left[\alpha_{j(t)\rightarrow i(t)}^{D,l}\times\mathbf{W}_5^{\text{Ori}}\hat{h}_{j(t)}^{\text{Ori},l-1}\|\alpha_{j(t)\rightarrow i(t)}^{S_{\text{Des}},l}\times\mathbf{W}_4^{\text{Des}}\hat{h}_{i(t)}^{\text{Des},l-1}\right]\right),$$
 (7)

where Eqn. (7) captures the influence from neighbors. For the node  $j$  in layer  $l$ , we have

$$h_{j(t)}^{\text{Ori},l}=h_{j(t)}^{\text{Ori},l-1}+\sigma\left(\sum_{i(t)\in\mathcal{N}_{j(t)}}\alpha_{j(t)\rightarrow i(t)}^{S_{\text{Ori}},l}\times\mathbf{W}_4^{\text{Ori}}\hat{h}_{j(t)}^{\text{Ori},l-1}\right),$$
 (8)

where  $\mathbf{W}_4^{\chi}$ ,  $\mathbf{W}_5^{\chi}$  and  $\mathbf{W}_6$  are the parameters learned from the deep learning layer, and  $\mathcal{N}_{i(t)}$  is the set of neighborhoods of node  $i(t)$  in graph  $\mathbf{G}$ .

Finally, we stack  $L$  layers to get the final representation for the node  $i$ , which is  $h_{i(t)}^{\chi}=h_{i(t)}^{\chi,L}$ . We use a self-attention mechanism<sup>5</sup> to generate a sequence representation for each center, which is subsequently used to calculate the posterior distribution for the latent center’s initial state. This mechanism focuses on generating a comprehensive sequence representation for each node, which is crucial for accurately estimating the posterior distribution of the latent center’s initial state.

We let  $z_i^{t,\text{Ori}}$  and  $z_i^{t,\text{Des}}$  represent the latent dynamics of the original and destination centers at timestamp  $t$ , respectively. Moreover,  $z_{j\rightarrow i}^{t,\text{Ori-Des}}$  is the latent dynamics of the delivery route  $j\rightarrow i$ . When  $t=0$ ,  $z_i^{0,\chi}, \chi\in\{\text{Ori},\text{Des}\}$  is the initial latent state of center  $i$ . Based on the initial states of the origin and destination, we can then compute the initial states of the delivery route  $z_{j\rightarrow i}^{0,\text{Ori-Des}}$ . The initial states are given by

$$z_i^{0,\chi}\sim\mathbb{P}\left(z_i^{0,\chi}\right)\approx q_\phi\left(z_i^{0,\chi}|\mathbf{G}\right)\sim\mathcal{N}\left(\mu_{z_i^{0,\chi}},\sigma_{z_i^{0,\chi}}\right),$$
 (9)

$$z_{j\rightarrow i}^{0,\text{Ori-Des}}=f_2\left(\left[z_j^{0,\text{Ori}}\|z_i^{0,\text{Des}}\right]\right),$$
 (10)

where  $\phi=\{(\mu_{z_i^{0,\chi}},\sigma_{z_i^{0,\chi}}),\chi\in\{\text{Ori},\text{Des}\},i\in\mathcal{V}\}$ . In Eqn. (9), we define  $q_\phi\left(z_i^{0,\chi}|\mathbf{G}\right)$  as the posterior distribution, in which  $z_i^{0,\chi}$  is sampled from a Normal distribution, with  $\mu_{z_i^{0,\chi}},\sigma_{z_i^{0,\chi}}=f_1\left(u_i^\chi\right)$  being a function of  $u_i^\chi$ . Here,  $u_i^\chi$  is an aggregation of weighted observations across the sequence, designed to contain important features and temporal dependencies among nodes. Specifically,  $u_i^\chi$  is obtained by taking the average of node representations and applying a nonlinear transformation  $u_i^\chi=\frac{1}{N}\sum_t\sigma\left((\mathbf{b}_i^\chi)^T\hat{h}_{i(t)}^\chi\hat{h}_{i(t)}^\chi\right)$ , and  $\mathbf{b}_i^\chi=\text{tanh}\left(\left(\frac{1}{N}\sum_t\hat{h}_{i(t)}^\chi\right)\mathbf{W}_7\right)$ , where  $\mathbf{W}_7$  is the hidden weight matrix,  $\text{tanh}(\cdot)$  is a hyperbolic tangent transformation and  $\hat{h}_{i(t)}^\chi=h_{i(t)}^\chi+TE(\Delta t)$ . In Eqn. (10), the relationship between the hidden states of the delivery route and its origin and destination is captured by  $f_2:\mathbb{R}^{2d}\rightarrow\mathbb{R}^d$ .

<sup>5</sup> Self-attention mechanism offers improved parallelization compared to traditional recurrent models like RNN and LSTM, enabling faster training and addressing the issue of vanishing/exploding gradient in such models.

### 3.5. Step 3: ODE Generative Model and Decoder for Order Delivery Time Optimization

Once the latent initial states for nodes and edges are computed, the next step is to establish the ODE that describes the dynamics of the delivery system. In multi-center dynamical systems, the latent node and edge states evolve concurrently over time. For example, consider a center that experiences delays due to a large volume of orders. This delay would consequently affect the delivery time to its destinations and may further propagate to other centers. To address such scenarios, we introduce coupled ODE functions for edges and nodes to mathematically capture the interconnected dynamics.

We first transform the latent state of edge  $z_{j\rightarrow i}^{t,\text{Ori}-\text{Des}}$  to a scalar, and define  $\mathbf{Q}^t\in\mathbb{R}^{N\times N}$  as a matrix where the corresponding  $(j,i)$  entry is

$$Q_{ji}^t=f_3\left(z_{j\rightarrow i}^{t,\text{Ori}-\text{Des}}\right)$$
 (11)

where  $f_3:\mathbb{R}^d\rightarrow\mathbb{R}$ . Define  $\mathbf{D}^t$  as a diagonal matrix where  $D_{jj}^t=\sum_{i\in\mathcal{N}_{i(t)}}Q_{ji}^t$  that sums over the neighbors of  $j$ . To normalize  $\mathbf{Q}^t$  by the message passing from neighbors, we define  $\tilde{\mathbf{Q}}^t=(\mathbf{D}^t)^{-1}\mathbf{Q}^t$ .

Next, we construct the system dynamics on latent states at both the center level and delivery route level. Let  $\mathbf{Z}^0=[\mathbf{Z}^{0,\text{Ori}}\|\mathbf{Z}^{0,\text{Des}}]\in\mathbb{R}^{N\times 2d}$  be the matrix of latent states for all nodes, serving separately as the origin and the destination centers, and let  $\mathbf{Z}^{t,\chi}=\{z_i^{t,\chi}\}_{i\in\mathcal{V}}$  represent the latent state for the delivery center with type- $\chi$  at time  $t$ . The latent state of the delivery route at time step  $t$  is represented by  $z_{j\rightarrow i}^{t,\text{Ori}-\text{Des}}$ . The delay spreads through the delivery network, so similar to the epidemic model (Beckley et al. 2013), the change rate of the latent state for the delivery center is proportional to the delay diffusion from neighbors and the self-delay recovery rate:

$$\frac{d\mathbf{Z}^{t,\chi}}{dt}=\underbrace{\sigma\left(\tilde{\mathbf{Q}}^t\mathbf{Z}^{t,\chi}\mathbf{W}_z\right)}_{\text{delay diffusion from neighbors}}-\underbrace{\mathbf{Z}^{t,\chi}}_{\text{self delay recovery}}\quad\text{(delivery center)}$$
 (12)

where  $\mathbf{W}_z\in\mathbb{R}^{d\times d}$  is the weight matrix;  $\sigma(\cdot)$  is a Gaussian Error Linear Unit activation function. For the delivery route, the change rate of the latent state is determined by both the origin and destination-dependent latent states, as well as the route-dependent latent state, so the ODE for the delivery route is:

$$\frac{dz_{j\rightarrow i}^{t,\text{Ori}-\text{Des}}}{dt}=\underbrace{f_4\left(\left[z_j^{t,\text{Ori}}\|z_i^{t,\text{Des}}\right]\right)}_{\text{origin/destination-dependent latent state}}+\underbrace{f_5\left(z_{j\rightarrow i}^{t,\text{Ori}-\text{Des}}\right)}_{\text{route-dependent latent state}}\quad\text{(delivery route)}$$
 (13)

where  $f_4:\mathbb{R}^{2d}\rightarrow\mathbb{R}^d$  is a function that transforms the concatenation of two nodes to the latent state of their corresponding edge and  $f_5:\mathbb{R}^d\rightarrow\mathbb{R}^d$  accounts for the self-evolution of the temporal edges.

Finally, we use the following model to estimate the order-level prediction time, using the latent states at the route level  $z_{j\rightarrow i}^{t,\text{Ori}-\text{Des}}$ , as well as the order-level information. In this model, we have the

extra feature information of order  $k$  sent from node  $j$  to node  $i$  at time  $t$ , including the quantity of products, SKU, and SKU features, denoted as  $\xi_{k,j\rightarrow i}^t$ . Finally, we can obtain the estimated delivery time of the order  $k$ :

$$\hat{y}_{k,j\rightarrow i}^t=f_6(\mathbf{W}_y z_{j\rightarrow i}^{t,\text{Ori-Des}},\xi_{k,j\rightarrow i}^t),$$
 (14)

where  $\mathbf{W}_y\in\mathbb{R}^{d\times d'}$  is the learnable weights; the function  $f_6:\mathbb{R}^{(d'+d_2)}\rightarrow\mathbb{R}$  predicts the delivery time based on the order-level information  $\xi_{k,j\rightarrow i}^t$  and the latent states of the edge between origin  $j$  and destination  $i$ .

After constructing the prediction model for delivery time, we proceed with the joint training of the encoder, generative model, and decoder. Define the loss function, which we call the revenue-based reconstruction loss, as follows:

$$\ell(\theta,\phi)=-\frac{1}{|\mathcal{K}_{\text{train}}|}\sum_{k\in\mathcal{K}_{\text{train}}}\left(\left[c_e(\hat{y}_{k,j\rightarrow i}^t-y_{k,j\rightarrow i}^t)^+\right]^2+\left[c_a(y_{k,j\rightarrow i}^t-\hat{y}_{k,j\rightarrow i}^t)^+\right]^2\right)\\-\text{KL}\left(\prod_{i=1}^Nq_\phi\left(z_i^{0,x}|\mathcal{G}\right)\|\mathbb{P}\left(\mathbf{Z}^0\right)\right),$$

where  $y_{k,j\rightarrow i}^t$  denotes the true delivery time of order  $k\in\mathcal{K}_{\text{train}}$ ;  $\theta$  and  $\phi$  represent the model parameters for the encoder and decoder, respectively, and  $\mathbf{Z}^0$  is assumed to follow a standard normal distribution.

We show in Appendix C that the revenue-based reconstruction loss  $\ell(\theta,\phi)$  is an Evidence Lower Bound (ELBO) under some regularity conditions. In our designed framework, we train our model by minimizing the revenue-based reconstruction loss. This loss comprises two components: the first term represents the reconstruction loss measured by the mean squared error (MSE) of the delivery times for all training orders, as we discussed above, while the second term corresponds to the KL divergence.

## 4. Results

In this section, we conduct a comprehensive performance evaluation of our proposed methods against several state-of-the-art benchmarks from both the deep learning literature as well as the delivery time prediction literature. We also analyze the revenue impact of each model and data component to understand their implications for platform profitability and cost management.

### 4.1. Experiment Setup

RRS operates a logistics network organized into seven regions, each anchored by a national distribution center (DC) and supported by regional DCs (Guo et al. 2021). This study focuses on the three regions of North China, South China, and Southeast China, which collectively account

for 57.1% of China’s population and 84.5% of total orders (Figure 4a). To reduce the graph size and address the large number of inactive DCs in the dataset, we analyze this subset. Each order includes three key types of information: (1) spatial details of origin and destination, (2) temporal details such as delivery time and the latest estimated delivery time, and (3) order-level details like product quantities and SKU features. Given the substantial volume of orders in the dataset, we focus on a manageable subset: the first 15 days of July, August, and September in 2019. This selection allows us to analyze seasonal trends and ensure sufficient data for robust training and evaluation.

For each month, we use the orders in the first  $\zeta_1=10$  days as training data, denoted as  $K_{\text{train}}$ , and the orders in the following  $\zeta_2=5$  days as the test data set. In July and August, there are 76 delivery routes and 48 centers, which cover 277,761 and 281,866 orders, respectively. There were 308,031 orders in September, which contain 75 delivery routes and 47 centers. In the RRS logistics network, the life cycle of an order starts from the entry into system processing (marked as *XF*) to the final receipt by the customer (marked as *QS*), including the transportation between the origin center and the destination center, and the end delivery from the last-mile hub to customers, see Figure 4b. To simplify the process of order delivery, we calculate the time between *XF* and *QS* as the true delivery time.

The training process is described as follows. We split our data into a series of rolling time windows, each with  $(M_1+M_2)$  orders. The initial ten orders within each window are used to learn the initial latent states  $\mathbf{Z}_0$ . The dependency relationship with the subsequent  $M_2$  orders<sup>6</sup> is used to learn the dynamics through the generative model<sup>7</sup>. More specifically, we first run the encoder to compute the posterior distribution of  $q_\phi(z_i^{0,X}|\mathcal{G})$  for each center based on the initial ten orders across all rolling time windows. From  $q_\phi(z_i^{0,X}|\mathcal{G})$ , we sample the latent center initial state  $z_j^{0,\text{Ori}}$  and  $z_i^{0,\text{Des}}$  from this posterior distribution, and compute the initial states for the edges  $z_{j\rightarrow i}^{0,\text{Ori-Des}}=f_2([z_j^{0,\text{Ori}}||z_i^{0,\text{Des}}])$ , where  $f_2(\cdot)$  is defined in Eqn. (10). Next, we run the generative model defined by the ODE functions on the node and edge levels, using Eqns. (12) and (13) to compute the latent states for predicted nodes and edges in the future. Finally, in Eqn. (14) we run the decoder to compute the mean of each decoding distribution, through which to predict the delivery time at the order level  $\hat{y}_{k,j\rightarrow i}^t$  starting from the  $(M_1+1)^{\text{th}}$  orders in our datasets<sup>8</sup>.

<sup>6</sup> One can increase the batch size  $M_2$  to improve computation efficiency.

<sup>7</sup> Due to the lack of sufficient histories for the first  $M_2$  orders in our training data, they are excluded from the loss function calculation.

<sup>8</sup> In our experiments, we take  $M_1=10$ , and  $M_2=5$ .

(a) Map of China & three regions

Jinan, Hangzhou, Foshan

- North China, the proportion of the population is 12.1%
- Southeast China, the proportion of the population is 31.2%
- South China, the proportion of the population is 13.8%

The proportion of the orders in the areas above is about 84.5%.

(b) Delivery process for RRS

1. System Processing (XF)
2. Origin Center
3. Also the destination center? (Decision Point)
   - If yes, flow proceeds directly to Last-mile Hub.
   - If no, flow proceeds to Destination Center.
4. Destination Center (Leads to Last-mile Hub)
5. Last-mile Hub
6. Sign In (QS)
**Figure 4** Illustration of the RRS Data. Three delivery regions and national centers in RRS logistics are presented in (a). The simplified delivery process for RRS is presented in (b) starting from XF (i.e., entry into system processing) and ending at QS (i.e., final receipt by the customer).

### 4.2. Performance Evaluation

To establish a context, we discuss the methods developed in the delivery time prediction literature, which we use as the benchmarks:

- Regression Tree (Guo et al. 2022): This method utilizes a nonparametric regression approach to predict a target variable by employing binary recursive partitioning. It constructs a hierarchical tree of branching rules that capture nonlinear relationships within the data.
- Quantile Regression (Sun et al. 2012): Unlike ordinary least square regression, which estimates the conditional mean of the response variable, Quantile Regression is employed to estimate the conditional quantiles of the response variable. This method is widely used for distribution modeling and provides robustness against outliers in response measurements.
- Cost-sensitive Quantile Regression Forests (CQRF) (Salari et al. 2022): This method is an amalgamation of the previously mentioned techniques. It introduces a modification to the random forest algorithm by utilizing quantile regression to estimate conditional quantiles of the response variable at leaf nodes. This modification enables improved accuracy in capturing the distributional characteristics of the response variable.

We next discuss the deep learning methods for delivery time predictions. We want to emphasize that while all the deep learning models in the comparison make node-level predictions, our approach provides predictions at the order level, which offers a more granular level of detail. Consequently,

we adapt the objective functions to align with our prediction tasks for the deep learning models to ensure a more meaningful comparison.

- Origin-Destination Travel Time Estimation (OD-TTD): We follow de Araujo and Etemad (2021) to use OD-TTE to model the temporal dependencies of prior deliveries, which was used to discover spatio-temporal patterns in OD displacements.
- Neural Relational Inference (NRI) (Kipf et al. 2018): This model is a variational order encoder-based relation inference model. The encoder infers the static graph structure among nodes and the GNN-based decoder uses the inferred graph to predict the node features in the future. We adapt the reconstruction loss within the ELBO to be order-level predictions.
- Heterogeneous HyperGraph Neural Network (H<sup>2</sup>GNN) (Zhang et al. 2023): This model is a variation of inductive representation learning (GraphSAGE), which encodes the graph structure knowledge within orders and attributes into hyperedge embedding and node embedding. Here, each hyperedge represents an order and each node represents the attribute of order. It aims to capture the high-level interactions within orders and attributes using the hypergraph.
- Coupled Graph ODE (CG-ODE) (Huang et al. 2021): This generative model learns the dynamics of nodes and edges with a graph neural network-based ODE. It learns two ODE functions for modeling the dynamics of edges and nodes based on their latent representations respectively. The original model utilizes discrete observations on both edges and nodes and makes discrete temporal predictions.

To quantify the impacts of various delivery time presentation strategies on revenue, we take inspiration from the classical newsvendor problem. We use empirical revenue loss to compute the monetary losses associated with different estimated delivery times shown to customers. This function allows us to systematically evaluate the trade-offs between the risk of delivery delays and the negative customer reactions due to longer than expected delivery times. The empirical revenue loss is defined as

$$\text{revenue loss}(c_d, c_e) = \frac{1}{|\mathcal{K}_{\text{test}}|} \sum_{k \in \mathcal{K}_{\text{test}}} \ell_c(y_{k,j \to i}^t, \hat{y}_{k,j \to i}^t)$$

where the check function (or pinball loss) is

$$\ell_c(y_{k,j \to i}^t, \hat{y}_{k,j \to i}^t) = \begin{cases} c_d(\hat{y}_{k,j \to i}^t - y_{k,j \to i}^t) & \text{if } y_{k,j \to i}^t < \hat{y}_{k,j \to i}^t, \\ c_e(y_{k,j \to i}^t - \hat{y}_{k,j \to i}^t) & \text{otherwise,} \end{cases}$$

where the parameters  $c_e$  and  $c_d$  in the proposed loss function dictate the revenue loss in dollars attributed to late and early deliveries, respectively.

From empirical data in Cui et al. (2024), in our experiments, the values for  $c_e$  and  $c_d$  have been set at \$2.46 and \$0.73, respectively<sup>9</sup>. It is important to note, however, that these values are

<sup>9</sup> It is reported in Cui et al. (2024) that one-day slower promise decreases profits by \$2.46 per order. Cui et al. (2024) empirically estimates the effect of one-day later delivery on retention and return rate, given by -0.25% and 0.58% from

not fixed and can vary depending on the specific context or operational framework of different platforms. Each platform may, based on its internal empirical experiences and customer feedback, opt for different values of revenue loss penalties to better align with its service delivery goals and customer satisfaction indices. This flexibility allows platforms to customize their strategy in a way that maximally reduces negative customer experiences and optimizes financial outcomes.

In practical transportation scenarios, goods are often shipped in batches (Chen and Lee 2008). To account for this, we extend our experiments beyond the empirical asymmetric revenue loss function by introducing a batching transportation revenue loss function to simulate real-world logistics practices. For example, orders from the same neighborhood received at different times may be grouped and transported by a single vehicle. To reflect this batching process, we divide a day into three time blocks: 0–8 AM, 8–4 PM, and 4–12 AM. If the estimated delivery time and the actual delivery time fall within the same time block, the order is considered on time. Otherwise, the mismatch is measured as the number of time blocks separating the two, denoted by  $\eta$ . The revenue loss is then calculated as  $c_e\eta/3$  for late deliveries and  $c_d\eta/3$  for early deliveries, reflecting proportional penalties based on the timing deviation.

Our S<sup>2</sup>-ODE model consistently outperforms the best benchmarks across all months in terms of revenue loss per order, batching transportation revenue loss in Figure 5, and the Mean Absolute Percentage Error (MAPE) (detailed results in Table E3).

**Non-Batching Transportation Revenue Loss: per Order:** In terms of revenue loss per order, S<sup>2</sup>-ODE achieves the lowest values across all three months (Figure 5a). In September, our model achieves a revenue loss of \$0.71 per order. The best benchmark, CG-ODE, incurs a loss of \$1.24 per order, which is 75.4% higher than our model. The second-best benchmark, quantile regression from Sun et al. (2012), has a loss of \$1.33 per order, 88.1% higher than S<sup>2</sup>-ODE. In August, S<sup>2</sup>-ODE shows a revenue loss of \$0.76 per order. The best benchmark, quantile regression, shows a loss of \$1.20 per order, 57.6% higher than our model. The second-best benchmark, CG-ODE, has a loss of \$1.24 per order, 62.8% higher than S<sup>2</sup>-ODE. In July, our model achieves a revenue loss of \$0.70 per order. The best benchmark, NRI (Kipf et al. 2018), incurs a loss of \$0.97 per order, 38.9% higher than our model. The second-best benchmark, CG-ODE, records a loss of \$1.11 per order, 58.5% higher than S<sup>2</sup>-ODE.

**Batching Transportation Revenue Loss:** For batching transportation revenue loss, S<sup>2</sup>-ODE also demonstrates superior performance (Figure 5b). In September, our model achieves a batching cost per order of \$0.71. The best benchmark, quantile regression, incurs a batching cost of \$1.32 per order, which is 86.21% higher than our model. The second-best benchmark, NRI, exhibits a

their Table 5. Combining with the quantity-weighted average profit per order from their Table 1, we can compute potential profit loss, which is defined as  $\frac{0.6\times 49.41+1.21\times 99.02+1.21\times 95.13}{1.21+1.21+0.6}\times(0.0058+0.0025)=\$0.73$ .

cost of \$1.37 per order, 93.1% higher than S<sup>2</sup>-ODE. In August, S<sup>2</sup>-ODE achieves a batching cost per order of \$0.76. The best benchmark, quantile regression, has a cost of \$1.21 per order, 59.4% higher than our model. The second-best benchmark, NRI, yields a cost of \$1.26 per order, 65.1% higher than S<sup>2</sup>-ODE. In July, our model records a batching cost per order of \$0.70. The best benchmark, NRI, incurs a cost of \$1.03 per order, 47.3% higher than S<sup>2</sup>-ODE. The second-best benchmark, CG-ODE, has a cost of \$1.15 per order, 63.0% higher than our model.

**MAPE:** Regarding prediction accuracy measured by MAPE, S<sup>2</sup>-ODE consistently achieves the lowest errors across all months. In September, our model attains a MAPE of 31.7%. The best benchmark, NRI, attains a MAPE of 35.2%, while CG-ODE has a MAPE of 43.7%. In August, S<sup>2</sup>-ODE achieves a MAPE of 32.9%. The best benchmark, NRI, indicates a MAPE of 37.5%, followed by DNN with a MAPE of 41.4%. In July, our model records a MAPE of 30.8%, outperforming the best benchmark, NRI, and the second-best, CG-ODE.

| Model               | July Loss (approx.) | July Sig. | August Loss (approx.) | August Sig. | September Loss (approx.) | September Sig. |
|---------------------|---------------------|-----------|-----------------------|-------------|--------------------------|----------------|
| S <sup>2</sup> -ODE | 1.0                 | -         | 1.0                   | -           | 1.0                      | -              |
| H <sup>2</sup> GNN  | 1.5                 | ***       | 1.5                   | ***         | 1.5                      | ***            |
| CG-ODE              | 1.5                 | ***       | 1.5                   | ***         | 1.5                      | ***            |
| NRI                 | 1.5                 | ***       | 1.5                   | ***         | 1.5                      | ***            |
| OD-TTE              | 1.5                 | ***       | 2.0                   | ***         | 2.0                      | ***            |
| Gradient Boosting   | 2.0                 | ***       | 2.5                   | ***         | 2.5                      | ***            |
| Adaboost            | 3.0                 | ***       | 3.0                   | ***         | 3.0                      | ***            |
| Quantile Regression | 1.5                 | ***       | 2.0                   | ***         | 2.0                      | ***            |
| Regression Tree     | 2.0                 | ***       | 2.5                   | ***         | 2.5                      | ***            |
| DNN                 | 1.5                 | ***       | 2.0                   | ***         | 2.0                      | ***            |
| SAA                 | 2.5                 | ***       | 3.0                   | ***         | 3.0                      | ***            |
| CQRF                | 1.5                 | ***       | 2.0                   | ***         | 2.0                      | ***            |

Revenue loss in dollar (\$)

(a) Non-batching transportation setting

| Model               | July Loss (approx.) | July Sig. | August Loss (approx.) | August Sig. | September Loss (approx.) | September Sig. |
|---------------------|---------------------|-----------|-----------------------|-------------|--------------------------|----------------|
| S <sup>2</sup> -ODE | 0.7                 | -         | 0.8                   | -           | 0.8                      | -              |
| H <sup>2</sup> GNN  | 1.5                 | ***       | 1.5                   | ***         | 1.5                      | ***            |
| CG-ODE              | 1.5                 | ***       | 1.5                   | ***         | 1.5                      | ***            |
| NRI                 | 1.0                 | ***       | 1.2                   | ***         | 1.2                      | ***            |
| OD-TTE              | 1.5                 | ***       | 2.0                   | ***         | 2.0                      | ***            |
| Gradient Boosting   | 2.0                 | ***       | 2.5                   | ***         | 2.5                      | ***            |
| Adaboost            | 3.0                 | ***       | 3.0                   | ***         | 3.0                      | ***            |
| Quantile Regression | 1.5                 | ***       | 1.2                   | ***         | 1.5                      | ***            |
| Regression Tree     | 2.0                 | ***       | 2.0                   | ***         | 2.0                      | ***            |
| DNN                 | 1.5                 | ***       | 1.5                   | ***         | 1.5                      | ***            |
| SAA                 | 2.5                 | ***       | 2.5                   | ***         | 2.5                      | ***            |
| CQRF                | 1.5                 | ***       | 1.5                   | ***         | 1.5                      | ***            |

Revenue loss in dollar (\$) under batching transportation setting

(b) Batching transportation setting

**Figure 5** Revenue loss of benchmarks. We conduct pairwise t-tests to compare the revenue loss per order between our method and each benchmark metric. Statistical significance is denoted as follows: \* signifies  $p < 0.05$ , \*\* signifies  $p < 0.01$ , \*\*\* signifies  $p < 0.001$ .

### 4.3. Revenue Impact Analysis of the Revenue-Centered Loss Function

We first perform a revenue impact analysis of our loss function, in comparison with the conventional symmetric loss function (i.e., MSE loss) (Section 4.3.1). We next demonstrate the effects of the loss function on the presented information about delivery time (Section 4.3.2).

#### 4.3.1. Revenue Analysis of the Empirical Asymmetric Revenue-centered and Symmetric Loss Function.

Figure 6 illustrates the significant revenue benefits of adopting an empirical asymmetric revenue-centered loss function over the symmetric MSE loss function, while maintaining the same model architecture. Table E4 in Appendix E shows that across all three months, the S<sup>2</sup>-ODE model trained with the empirical asymmetric revenue-centered loss function consistently outperforms the model trained with MSE on both revenue-based metrics: non-batching loss at order level and batching transportation loss.

The model trained with the asymmetric revenue-centered loss function achieves significantly lower revenue losses compared to the one trained with MSE. For instance, in July, the revenue loss with the asymmetric loss function is \$0.70, compared to \$1.13 with MSE—a 38.1% increase. Similarly, in August, the revenue loss decreases by 45.3%, from \$1.39 with MSE to \$0.76. In September, the improvement is even more pronounced, with a 58.9% reduction in revenue loss, dropping from \$1.71 with MSE to \$0.71. These results clearly demonstrate that directly optimizing for revenue yields significantly better outcomes than relying on MSE.

For batching transportation loss, the empirical asymmetric revenue-centered loss function also delivers superior performance. In July, batching loss is \$0.70 for S<sup>2</sup>-ODE, compared to \$1.16 when changing the loss function to MSE, representing a 39.7% increase. In August and September, batching loss decreases by 36.7% and 46.6%, respectively.

#### 4.3.2. Effects of Revenue-Centered Loss Functions on Information Presentation.

Figure 7 compares the effects of our revenue-centered asymmetric loss function and traditional MSE loss on the presented time gap (displayed versus actual delivery time) and revenue loss. The top row shows time gap distributions for three methods: our S<sup>2</sup>-ODE model with asymmetric losses (left), the same model architecture while replacing the loss function with MSE (middle), and the RRS platform’s method (right).

The asymmetric loss model results in a wider distribution for late orders and a narrower distribution for early orders. This pattern arises from the platform’s higher penalty for early deliveries, prompting our model to limit early delivery occurrences and push the distribution towards later deliveries. In contrast, both the predictions adopted by RRS and a model trained with MSE losses exhibit relatively symmetric distributions of early and late deliveries. Neither of these methods

Trained with revenue loss

Trained with MSE

July \*\*\* August \*\*\* September \*\*\*

0.5 0.7 0.9 1.1 1.3 1.5 0.5 0.7 0.9 1.1 1.3 1.5 0.5 0.7 0.9 1.1 1.3 1.5

Revenue loss in dollar (\$)

(a) Non-batching transportation setting

July August September

Trained with revenue loss

Trained with MSE

0.5 0.7 0.9 1.1 1.3 1.5 1.7 1.9 0.5 0.7 0.9 1.1 1.3 1.5 1.7 1.9 0.5 0.7 0.9 1.1 1.3 1.5 1.7 1.9

Revenue loss in dollar (\$) under batching transportation setting

(b) Batching transportation setting

![](_page_22_Figure_1.jpeg)

**Figure 6** Revenue impact analysis of the loss function. We conduct pairwise t-tests to compare the revenue loss per order between our method and each benchmark metric. Statistical significance is denoted as follows: \* signifies  $p < 0.05$ , \*\* signifies  $p < 0.01$ , \*\*\* signifies  $p < 0.001$ .

incorporate the cost asymmetry between early and late deliveries, therefore, they lack the targeted adjustments needed to optimize revenue effectively.

In the bottom row of Figure 7, the revenue loss distributions further highlight the effectiveness of our asymmetric loss model. For our model, revenue losses from early and late deliveries are more balanced, indicating that our model achieves an optimal trade-off between minimizing high-cost early deliveries and managing late deliveries. By strategically reducing the frequency of costly early deliveries, the model limits high-penalty occurrences.

In comparison, the model with MSE losses, as well as the model adopted by RRS, shows a wider revenue loss distribution for early deliveries, indicating that it does not sufficiently account for the higher penalties of early timing errors. Consequently, revenue loss is significantly larger for early orders under the MSE model, which fails to achieve the balance that our asymmetric loss model offers.

### 4.4. Revenue Impact Analysis of Data and Model Design

We perform a revenue impact analysis to demonstrate the value of each component in the S<sup>2</sup>-ODE model. The results demonstrate the critical role of network data, dynamic components, and continuous-time modeling in reducing revenue losses in the home appliance retail sector. Detailed results can be found in Table E.3 in Appendix E.

• **Network Data:** We first analyze how network data affects revenue loss and batching transportation loss across all months. We evaluate the performance by modifying the network structure, considering two scenarios: using a fully connected network and removing half of the network edges.

(a) Time gap (asymmetric loss) (b) Time gap (MSE loss) (c) Time gap (RRS Estimation)

(d) Revenue loss (asymmetric loss) (e) Revenue loss (MSE loss) (f) Revenue loss (RRS Estimation)

![](_page_23_Figure_1.jpeg)

**Figure 7** Distribution of time gap (upper panel) and revenue loss (lower panel) for S<sup>2</sup>-ODE with asymmetric, MSE loss, and estimated delivery time predicted by RRS.

When removing network data completely by replacing the observed networks with a fully connected network, the model exhibits worsened performance. In July, the revenue loss increases from \$0.70 (with observed static and temporal networks) to \$0.75, a relative increase of 6.92%. Similarly, the batching loss increases from \$0.70 to \$0.75, also a 6.06% increase. In August, removing the network information results in a revenue loss of \$0.79, compared to \$0.76 with observed network, a 3.06% increase. The batching loss rises from \$0.76 to \$0.79, a relative increase of 3.35%. In September, revenue loss increases from \$0.71 to \$0.74, a relative increase of 4.71%. The batching loss similarly rises by 3.15%, from \$0.71 to \$0.73.

For the removal of half edges, where network sparsity is artificially introduced, the results indicate moderate degradation across metrics. In July, revenue loss increases from \$0.70 to \$0.74, a relative increase of 6.44%, while batching loss rises by 6.21%, from \$0.70 to \$0.75. In August, revenue loss increases by 4.22%, from \$0.76 to \$0.79, and batching loss rises by 5.00%, from \$0.76 to \$0.80. In September, revenue loss increases by 9.45%, from \$0.71 to \$0.77, while batching loss increases by 9.03%, from \$0.71 to \$0.77.

These results suggest the importance of preserving network structure in minimizing revenue losses, with revenue losses increasing by 3.06% to 9.45% and batching losses rising by 3.15% to 9.03% when network data is reduced or removed.

• **Dynamic and Temporal Information:** Comparing the full model with a static-only version highlights the substantial revenue losses incurred when dynamic information is removed. Switching

to static data increases non-batching revenue losses by 36.55% in September (from \$0.71 to \$0.97 per order), 37.48% in August (from \$0.76 to \$1.05), and 14.56% in July (from \$0.70 to \$0.80). For batching transportation loss, relying solely on static data led to increases of 13.81% in July (from \$0.71 to \$0.80 per order), 35.98% in August (from \$0.76 to \$1.03), and 34.88% in September (from \$0.70 to \$0.96). These results demonstrate that static data alone is inadequate for minimizing revenue and batching losses. Dynamic information plays a critical role, reducing losses by \$0.09 to \$0.27 per order.

**• Continuous-Time Dynamics:** We next analyze the performance of the  $S^2$ -ODE model when replacing continuous-time dynamics with discrete-time dynamics, modeled using an LSTM architecture. Across all three months, this modification leads to substantial increases in revenue loss and batching transportation loss. In terms of revenue loss, replacing continuous-time dynamics with discrete-time dynamics increases losses consistently across all months. In July, the revenue loss rises from \$0.70 (with continuous-time dynamics) to \$0.74, representing a 5.68% increase. Similarly, in August, the revenue loss increases from \$0.76 to \$0.80, a relative increase of 5.32%. The largest impact is observed in September, where revenue loss increases by 9.27%, from \$0.71 to \$0.77.

For batching transportation loss, a similar trend is observed. In July, the batching loss increases from \$0.70 to \$0.74, a 5.91% increase. In August, batching loss rises by 5.29%, from \$0.76 to \$0.80. The most significant increase is again in September, where batching loss grows by 10.31%, from \$0.71 to \$0.78.

**• Differentiating Origin and Destination Values:** We next analyze the revenue impact of differentiating the embeddings for origin and destination (O/D) centers in the  $S^2$ -ODE model. In July, non-batching revenue loss increases from \$0.70 (with differentiated embeddings) to \$0.83, representing an 18.60% increase. Similarly, in August, revenue loss rises from \$0.76 to \$0.97, a 26.97% increase. The largest performance drop occurs in September, where revenue loss grows by 28.02%, increasing from \$0.71 to \$0.91. The impact on batching transportation loss follows a similar pattern. In July, batching loss rises from \$0.70 to \$0.82, a 17.12% increase. In August, batching loss increases by 14.98%, from \$0.76 to \$0.87. In September, the batching loss grows from \$0.71 to \$0.89, a 25.73% increase.

### 4.5. Model Interpretability Analysis

We analyze the main components in the framework that allow for the modeling of the temporal and spatial aspects.

#### 4.5.1. Initial States of Delivery Centers.

We first analyze the learned initial states of distribution centers. Recall that a center’s initial state is defined as the embedding of the inception of the dynamic process, which is the starting point from which the ODE evolves.

| Method                  | July (Loss, Sig.) | August (Loss, Sig.) | September (Loss, Sig.) |
|-------------------------|-------------------|---------------------|------------------------|
| S <sup>2</sup> -ODE     | ~0.70             | ~0.75               | ~0.68                  |
| Discrete Dynamics       | ~0.75, ***        | ~0.85, ***          | ~0.75, ***             |
| Static Network          | ~0.80, ***        | ~1.00, ***          | ~0.95, ***             |
| Same O/D Embeddings     | ~0.90, ***        | ~1.15, ***          | ~1.05, ***             |
| Remove Half Edges       | ~0.75, ***        | ~0.90, ***          | ~0.85, ***             |
| Fully Connected Network | ~0.80, ***        | ~1.00, ***          | ~0.95, ***             |

Revenue loss in dollar (\$)

![](_page_25_Figure_1.jpeg)

(a) Non-batching transportation setting

| Method                  | July (Loss, Sig.) | August (Loss, Sig.) | September (Loss, Sig.) |
|-------------------------|-------------------|---------------------|------------------------|
| S <sup>2</sup> -ODE     | ~0.68             | ~0.70               | ~0.65                  |
| Discrete Dynamics       | ~0.75, ***        | ~0.80, *            | ~0.75, ***             |
| Static Network          | ~0.80, ***        | ~1.00, ***          | ~0.95, ***             |
| Same O/D Embeddings     | ~0.85, ***        | ~1.10, ***          | ~1.00, ***             |
| Remove Half Edges       | ~0.70, ***        | ~0.80, ***          | ~0.75, ***             |
| Fully Connected Network | ~0.75, ***        | ~0.85, *            | ~0.80, ***             |

Revenue loss in dollar (\$) under batching transportation setting

![](_page_25_Figure_3.jpeg)

(b) Batching transportation setting**Figure 8** Revenue impact analysis for data and model design components. We conduct pairwise t-tests to compare the revenue loss per order between our method (S<sup>2</sup>-ODE) and each benchmark. Statistical significance is denoted as follows: \* signifies  $p < 0.05$ , \*\* signifies  $p < 0.01$ , \*\*\* signifies  $p < 0.001$ .

We begin by analyzing the correlation within the embedding of the initial states for both origin and destination centers (Table 1). For origin centers, we observe that the inverse distance between centers has a statistically significant positive effect (coefficient = 15.9363,  $p < 0.01$ ). This suggests that as the distance between origin centers decreases, there is a significant increase in correlation, implying that closer centers exhibit stronger similarities in their initial states. However, for destination centers, the inverse distance effect on correlations is minimal and statistically insignificant. This discrepancy may arise from the greater diversity or dispersion in attributes among destination centers, reducing the influence of spatial proximity on initial state similarities.

We then examine whether the initial embeddings capture information about revenue losses for all orders originating from origin centers (second column) or arriving at destination centers (third column) (Table 2). The constant term is significant for both origin and destination centers, with coefficients of 0.87 and 0.97, respectively (both  $p < 0.01$ ), suggesting a baseline level of revenue loss associated with these centers, independent of embedding dimensions.

Among the embedding dimensions, the first feature dimension has a positive and significant effect on revenue loss for both origin centers (coefficient = 0.03,  $p < 0.01$ ) and destination centers

(coefficient = 0.06,  $p < 0.01$ ), indicating that this dimension captures information related to revenue loss. The second feature dimension, however, is not statistically significant for either origin or destination centers, with coefficients close to zero, suggesting limited predictive power regarding revenue loss. For the third feature dimension, the effect diverges: it is insignificant for origin centers but shows a significant negative effect for destination centers (coefficient = -0.16,  $p < 0.01$ ), suggesting that this dimension may capture attributes linked to lower revenue losses for destination centers specifically.

The adjusted R-squared values are 0.20 for origin centers and 0.57 for destination centers, with a higher F-statistic (21.03) for destination centers. This result suggests that the model has greater explanatory power in predicting revenue loss for destination centers compared to origin centers. The higher predictability suggests that destination centers may exhibit more stable or structured patterns in their attributes, which the model can effectively capture.

**Table 1** Regression Results on Correlation within (ALL) Origin and Destination Centers.

|                                  | Origin Centers    | Destination Centers |
|----------------------------------|-------------------|---------------------|
| Inverse distance between centers | 15.9363** (2.740) | 1.08 (1.85)         |
| Obs                              | 1128              | 1128                |
| Adj. R <sup>2</sup>              | 0.03              | -0.00               |
| F-stat                           | 33.82             | 0.34                |

**Table 2** Regression Results on Embedding of Origin and Destination Centers.

|                          | Revenue loss of Origin Centers | Revenue loss of Destination Centers |
|--------------------------|--------------------------------|-------------------------------------|
| Constant                 | 0.87** (0.03)                  | 0.97** (0.02)                       |
| First feature dimension  | 0.03** (0.01)                  | 0.06** (0.01)                       |
| Second feature dimension | 0.03 (0.08)                    | -0.00 (0.03)                        |
| Third feature dimension  | -0.03 (0.09)                   | -0.16** (0.04)                      |
| Obs                      | 32                             | 47                                  |
| Adj. R <sup>2</sup>      | 0.2                            | 0.57                                |
| F-stat                   | 3.65                           | 21.03                               |

#### 4.5.2. Spatial Distributions of the Revenue Losses.

We next analyze the spatial distribution of revenue losses caused by late arrivals at both the center and route levels, revealing regional patterns. In Figure 9a, where losses are aggregated at origin centers, the southern regions, particularly around Guangzhou and Nanning, show the highest revenue losses, as indicated by the large, opaque red circles. The Taiyuan center also experiences substantial losses. However, other coastal regions and areas in northern China display relatively lower revenue losses, suggesting that these regions experience fewer delays or that the financial impact of late deliveries is less severe in these areas.

Figure 9b presents the aggregation of revenue losses at the route level, where the connections between origin and destination centers are represented by red lines. The routes involving Foshan

stand out with high revenue losses, indicated by the thicker and more opaque lines connecting Foshan to other locations. Other prominent routes with high revenue losses can be observed connecting key northern cities such as Taiyuan and Zhengzhou. In contrast, the coastal routes and some routes within central China exhibit lower revenue losses, represented by thinner and more transparent lines. These patterns suggest that southern and inland routes tend to face more significant financial losses from late deliveries, while the coastal and northern regions, along with their routes, appear to have more efficient delivery processes with lower associated revenue losses.

This spatial analysis shows that it is essential to prioritize interventions in regions and routes with significant financial losses. In the south, logistical efficiency around key hubs such as Guangzhou, Nanning, and Foshan should be improved by optimizing delivery capacity, scheduling, and real-time tracking of delays. For high-loss routes like those connecting Foshan, Taiyuan, and Zhengzhou, dynamic resource allocation and routing adjustments could minimize delays and revenue impacts. Additionally, investigating the success factors of coastal and northern regions—where revenue losses are consistently lower—could provide insights into best practices for operational coordination and efficiency that can be adapted to underperforming areas. By focusing efforts on high-loss areas and leveraging insights from successful regions, platforms can enhance the resilience and efficiency of their delivery systems.

#### 4.5.3. Dynamic Evolution of Delivery Center Latent States.

In our examination of the dynamic evolution of latent states,  $\mathbf{Z}^{t,\chi}=\{z_i^{t,\chi}\in\mathbb{R}^d\}_{i\in\mathcal{V}}$  defined in Eqn. (12), we explore how these states change over time within the delivery network. To quantitatively assess this evolution, we compute the Mean Absolute Differences (MAD) between the initial state  $\mathbf{Z}^{0,\chi}=\{z_i^{0,\chi}\}_{i\in\mathcal{V}}$  and subsequent states at various time steps  $t$ . The MAD of center  $i$  is defined mathematically as:

$$\text{MAD}_i=\frac{1}{d}\sum_{k=1}^d|z_{i,k}^{t,\chi}-z_{i,k}^{t^\prime,\chi}|,$$

where  $z_{i,k}^{t,\chi}$  and  $z_{i,k}^{t^\prime,\chi}$  are the  $d$ -th entry of the latent states of center  $i$  at time  $t$  and  $t'$  respectively;  $|\cdot|$  takes the absolute value of the difference;  $d$  is the dimension of the latent state  $z_{i,k}^{t,\chi}$ . MAD measures the magnitude of latent state changes between two temporal points.

We compare the MAD values between latent states of future time steps  $\mathbf{Z}^{t,\chi}$  and the initial latent states  $\mathbf{Z}^{0,\chi}$  (Figure 10a). An observed increase in MAD values as time  $t$  involved underscores the model’s capability to capture the progressive divergence of latent states from their initial conditions. This trend reflects the temporal dynamics of the delivery system but also indicates the diminishing influence of initial states over time. This dynamic analysis highlights the advantages of our continuous-time modeling approach. Our model learns the dynamics of the latent states of the

(a) Late arrivals aggregated at origin center (b) Late arrivals aggregated at OD-route  
Figure 9 Revenue losses aggregated at centers (a) or route level (b). The transparency and radius/width is proportional to the revenue loss.

### Figure 10 (a): Mean absolute difference (MAD) vs Time (t)

| Time (t) | Mean Absolute Difference (MAD) (Approximate Center Line) |
|----------|----------------------------------------------------------|
| 1        | 0.5                                                      |
| 6        | 1.0                                                      |
| 11       | 1.5                                                      |
| 16       | 2.0                                                      |
| 21       | 2.5                                                      |

### Figure 10 (b): L2 norm of weights (Box Plot)

| Statistic (L2 Norm of Weights) | Dynamic Network (Approx.) | Static Network (Approx.) |
|--------------------------------|---------------------------|--------------------------|
| Median                         | 405                       | 330                      |
| Q1 (25th Percentile)           | 400                       | 325                      |
| Q3 (75th Percentile)           | 410                       | 340                      |
| Lower Whisker                  | 395                       | 320                      |
| Upper Whisker                  | 420                       | 345                      |
| Outliers                       | 360, 380                  | 280, 310                 |

(a) The  $x$ -axis is the time  $t$  and the  $y$ -axis is the MAD (b) Strength of attention in dynamic and static networks  
between  $\mathbf{Z}^{t,x}$  and  $\mathbf{Z}^{0,x}$   
Figure 10 Analysis of model dynamical components.

delivery system using ODE functions, allowing it to capture the evolution of the system in cases where transactional data between centers is sparse or unevenly distributed over time.

Furthermore, we compare the attention weights on the dynamic network and the static network (Eqn. (7)) using the  $L_2$  norm of their weights:  $\mathbf{W}_6[\alpha^{D,l}\times\mathbf{W}_5^{\text{Ori}}]$  for the dynamic network and  $\mathbf{W}_6[\alpha^{\text{SDes},l}\times\mathbf{W}_4^{\text{Des}}]$  for the static network. The results indicate that attention on the dynamic network, which captures temporal variations such as fluctuating delivery times, plays a more significant role compared to static attention, which primarily accounts for spatial information. Nevertheless, both dynamic and static factors contribute to the model’s performance.

## 5. Conclusion and Discussion

In this work, we developed a spatial network-based neural ODE model in estimating and strategically presenting delivery times within the home appliance retail sector. Our proposed framework,  $S^2$ -ODE, effectively addresses the challenges posed by temporal irregularities and spatial interdependencies in delivery systems. Unlike conventional approaches that focus on providing the most accurate delivery time estimates, we account for the asymmetric costs of early and late deliveries, which offer a more practical framework for minimizing revenue loss. Empirical results from the RRS delivery case study highlight the effectiveness of incorporating temporal and spatial components in strategic information disclosure. This approach achieves a significant reduction in revenue losses, ranging from 38.9% to 75.4% compared to benchmark methods, corresponding to savings of \$0.41 to \$0.53 per order. To the best of our knowledge, our work is the first to develop a deep learning model within the platforms and transportation literature that addresses the challenge of continuous-time prediction on spatial networks.

Our proposed framework extends beyond the home appliance retail sector and can be broadly applied to strategic delivery time display challenges across various industries, including services like Amazon Fresh and meal delivery platforms. These industries involve complex networks connecting suppliers and chain stores across multiple locations (Yu and Nagurney 2013). By leveraging our framework, platforms can effectively manage temporal irregularities and spatial interdependencies. While cost parameters may differ significantly depending on the operational context and strategic priorities of each platform, they can be flexibly adjusted based on empirical insights and customer feedback to align with service objectives. For instance, platforms specializing in perishable goods (Keskin et al. 2024), such as Amazon Fresh, typically incur higher costs for late deliveries. Consequently, their strategies may differ substantially from those employed by home appliance platforms like RRS.

Moreover, our framework is versatile and can be adapted to objectives beyond minimizing revenue loss. For instance, RRS’s specialized home appliance deliveries require specific equipment and installation procedures. In such cases, it is crucial to provide accurate delivery time estimates not only to customers but also to local installation teams for effectively scheduling installation services.

Both late and early deliveries can incur costs to the local labor team, which may be asymmetric as well. By considering socio-technical aspects in the objective function to minimize operational costs and leveraging the  $S^2$ -ODE framework, the company can optimize labor resource allocation and scheduling, and thus improve overall efficiency and service quality.

Furthermore, the ODE structure of our framework has the potential to address a broader range of industrial challenges associated with intricate network structures. In inventory planning, for example, goods are transshipped through a network of warehouses. Thus, the delivery times may exhibit strong correlations between chain locations and shared resource constraints. By modeling a graph structure that reflects dependencies and dynamics among units, our approach can potentially enhance delivery time prediction and optimize inventory management strategies. Similarly, for ridesharing platforms, our framework can effectively model the dynamics of traffic networks. By providing more accurate predictions of travel times, the platform has the potential to improve forecasts of drivers’ availability in a continuous time regime. This, in turn, enables the optimization of key operational decisions, such as driver-passenger matching and route planning (Yang et al. 2020, Banerjee et al. 2022).

Our study and model open up numerous avenues for future research. First, the proposed framework is based on assumptions regarding the structure of spatial and temporal dynamics; that is, the latent state evolves according to ODEs. While this approach offers a useful approximation, it may not fully capture the complexities of real-world delivery operations. Future research could assess the impact of these assumptions on predictive accuracy and explore modifications to better align the model with real-world scenarios. Second, the effectiveness of our model may vary across geographic regions and cultural contexts due to differences in traffic conditions, infrastructure, and consumer behavior. Factors such as urban density and road networks can significantly influence delivery time dynamics and, consequently, model performance. Therefore, it is important to validate and extend the model’s applicability across diverse regions. Third, while our model demonstrates strong performance in the home appliance retail sector, investigating its applicability in other industries is intriguing. Each sector may present unique challenges and dynamics that could impact the model’s effectiveness. For example, e-commerce, healthcare, and food delivery involve distinct logistical complexities, such as varying time sensitivity, perishability, and operational constraints. It would be valuable to evaluate the transferability of our model to these domains, assess its generalizability, and identify opportunities for domain-specific enhancements.

## References

Adam, H., He, P., and Zheng, F. (2023). Machine learning for demand estimation in long tail markets.  
*Management Science*.

Ban, G.-Y. and Rudin, C. (2019). The big data newsvendor: Practical insights from machine learning. *Operations Research*, 67(1):90–108.

Banerjee, S., Freund, D., and Lykouris, T. (2022). Pricing and optimization in shared vehicle systems: An approximation framework. *Operations Research*, 70(3):1783–1805.

Bauman, K. and Tuzhilin, A. (2022). Know thy context: parsing contextual information from user reviews for recommendation purposes. *Information Systems Research*, 33(1):179–202.

Bauman, K., Tuzhilin, A., and Unger, M. (2024). HyperCARS: Using hyperbolic embeddings for generating hierarchical contextual situations in context-aware recommender systems. *Information Systems Research*.

Beckley, R., Weatherspoon, C., Alexander, M., Chandler, M., Johnson, A., and Bhatt, G. S. (2013). Modeling epidemics with differential equations. *Tennessee State University Internal Report*.

Brody, S., Alon, U., and Yahav, E. (2022). How attentive are graph attention networks?

Bronstein, M. M., Bruna, J., Cohen, T., and Veličković, P. (2021). Geometric deep learning: Grids, groups, graphs, geodesics, and gauges. *arXiv preprint arXiv:2104.13478*.

Chen, B. and Lee, C.-Y. (2008). Logistics scheduling with batching and transportation. *European journal of operational research*, 189(3):871–876.

Chen, G., Huang, L., Xiao, S., Zhang, C., and Zhao, H. (2023a). Attending to customer attention: A novel deep learning method for leveraging multimodal online reviews to enhance sales prediction. *Information Systems Research*.

Chen, R. T., Rubanova, Y., Bettencourt, J., and Duvenaud, D. K. (2018). Neural ordinary differential equations. *Advances in neural information processing systems*, 31.

Chen, X., Wang, T., Thomas, B. W., and Ulmer, M. W. (2023b). Same-day delivery with fair customer service. *European journal of operational research*, 308(2):738–751.

Coleman, M. J. (2006). Population modeling with ordinary differential equations. *George Washington University*.

Cui, R., Lu, Z., Sun, T., and Golden, J. M. (2024). Sooner or later? promising delivery speed in online retail. *Manufacturing & Service Operations Management*, 26(1):233–251.

de Araujo, A. C. and Etemad, A. (2021). End-to-end prediction of parcel delivery time with deep learning for smart-city applications. *IEEE Internet of Things Journal*, 8(23):17043–17056.

Fang, Z., Long, Q., Song, G., and Xie, K. (2021). Spatial-temporal graph ode networks for traffic flow forecasting. In *Proceedings of the 27th ACM SIGKDD conference on knowledge discovery & data mining*, pages 364–373.

Feng, Q., Shanthikumar, J. G., and Wu, J. (2023). Contextual data-integrated newsvendor solution with operational data analytics (oda). *Available at SSRN 4668658*.

Gabel, S. and Timoshenko, A. (2022). Product choice with large assortments: A scalable deep-learning model. *Management Science*, 68(3):1808–1827.

Gao, C., Zhang, F., Wu, G., Hu, Q., Ru, Q., Hao, J., He, R., and Sun, Z. (2021). A deep learning method for route and time prediction in food delivery service. In *Proceedings of the 27th ACM SIGKDD Conference on Knowledge Discovery & Data Mining*, pages 2879–2889.

Guin, A. (2006). Travel time prediction using a seasonal autoregressive integrated moving average time series model. In *2006 IEEE intelligent transportation systems conference*, pages 493–498. IEEE.

Guo, X., Grushka-Cockayne, Y., and De Reyck, B. (2022). Forecasting airport transfer passenger flow using real-time data and machine learning. *Manufacturing & Service Operations Management*, 24(6):3193–3214.

Guo, X., Yu, Y., Allon, G., Wang, M., and Zhang, Z. (2021). Ririshun logistics: Home appliance delivery data for the 2021 manufacturing & service operations management data-driven research challenge. *Manufacturing & Service Operations Management*.

Han, J., Hu, M., and Shen, G. (2023). Deep neural newsvendor. *arXiv preprint arXiv:2309.13830*.

Huang, Z., Sun, Y., and Wang, W. (2020). Learning continuous system dynamics from irregularly-sampled partial observations. *Advances in Neural Information Processing Systems*, 33:16177–16187.

Huang, Z., Sun, Y., and Wang, W. (2021). Coupled graph ode for learning interacting system dynamics. In *The 27th ACM SIGKDD International Conference on Knowledge Discovery and Data Mining (SIGKDD)*.

Keskin, N. B., Li, C., and Song, J.-S. (2024). The blockchain newsvendor: Value of freshness transparency and smart contracts. *Management Science*.

Khiari, J. and Olaverri-Monreal, C. (2020). Boosting algorithms for delivery time prediction in transportation logistics. In *2020 International Conference on Data Mining Workshops (ICDMW)*, pages 251–258. IEEE.

Kim, H., Park, J., and Kwon, C. (2024). A neural separation algorithm for the rounded capacity inequalities. *INFORMS Journal on Computing*.

Kipf, T., Fetaya, E., Wang, K.-C., Welling, M., and Zemel, R. (2018). Neural relational inference for interacting systems. In *International conference on machine learning*, pages 2688–2697. PMLR.

Leng, Y., Ruiz, R., and Liu, X. (2024). Interpretable recommendations and user-centric explanations with geometric deep learning. *Available at SSRN 3696092*.

Levi, R., Pál, M., Roundy, R. O., and Shmoys, D. B. (2007). Approximation algorithms for stochastic inventory control models. *Mathematics of Operations Research*, 32(2):284–302.

Levi, R., Perakis, G., and Uichanco, J. (2015). The data-driven newsvendor problem: New bounds and insights. *Operations Research*, 63(6):1294–1306.

Li, P., Que, M., and Tuzhilin, A. (2023). Dual contrastive learning for efficient static feature representation in sequential recommendations. *IEEE Transactions on Knowledge and Data Engineering*, 36(2):544–555.

Li, P. and Tuzhilin, A. (2024). A dynamical system framework for exploring consumer trajectories in recommender system. *Available at SSRN 4847168*.

Li, Y., Wu, X., Wang, J., Liu, Y., Wang, X., Deng, Y., and Miao, C. (2021). Unsupervised categorical representation learning for package arrival time prediction. In *Proceedings of the 30th ACM International Conference on Information & Knowledge Management*, pages 3935–3944.

Ma, T., Hu, Y., Lu, Y., and Bhattacharyya, S. (2024). Customer engagement prediction on social media: A graph neural network method. *Information Systems Research*.

Macha, M., Foutz, N. Z., Li, B., and Ghose, A. (2024). Personalized privacy preservation in consumer mobile trajectories. *Information Systems Research*, 35(1):249–271.

Qin, Y., Wang, R., Vakharia, A. J., Chen, Y., and Seref, M. M. (2011). The newsvendor problem: Review and directions for future research. *European Journal of Operational Research*, 213(2):361–374.

Ruan, S., Long, C., Ma, Z., Bao, J., He, T., Li, R., Chen, Y., Wu, S., and Zheng, Y. (2022). Service time prediction for delivery tasks via spatial meta-learning. In *Proceedings of the 28th ACM SIGKDD Conference on Knowledge Discovery and Data Mining*, pages 3829–3837.

Russ, J. C. (2006). *The image processing handbook*. CRC press.

Salari, N., Liu, S., and Shen, Z.-J. M. (2022). Real-time delivery time forecasting and promising in online retailing: when will your package arrive? *Manufacturing & Service Operations Management*, 24(3):1421–1436.

Samtani, S., Zhu, H., Padmanabhan, B., Chai, Y., Chen, H., and Nunamaker Jr, J. F. (2023). Deep learning for information systems research. *Journal of Management Information Systems*, 40(1):271–301.

Song, Y., Wang, W., and Yao, S. (2024). Customer acquisition via explainable deep reinforcement learning. *Information Systems Research*.

Sun, C., Adamopoulos, P., Ghose, A., and Luo, X. (2022). Predicting stages in omnichannel path to purchase: A deep learning model. *Information Systems Research*, 33(2):429–445.

Sun, Y., Teow, K. L., Heng, B. H., Ooi, C. K., and Tay, S. Y. (2012). Real-time prediction of waiting time in the emergency department, using quantile regression. *Annals of emergency medicine*, 60(3):299–308.

Tian, H., Zheng, X., Zhao, K., Liu, M. W., and Zeng, D. D. (2022). Inductive representation learning on dynamic stock co-movement graphs for stock predictions. *INFORMS journal on computing*, 34(4):1940–1957.

Unger, M., Li, P., Cohen, M. C., Brost, B., and Tuzhilin, A. (2021). Deep multi-objective multi-stakeholder music recommendation. *NYU Stern School of Business Forthcoming*.

Vaswani, A., Shazeer, N., Parmar, N., Uszkoreit, J., Jones, L., Gomez, A. N., Kaiser, L., and Polosukhin, I. (2017). Attention is all you need. *Advances in neural information processing systems*, 30.

Wang, W., Li, B., Luo, X., and Wang, X. (2023). Deep reinforcement learning for sequential targeting. *Management Science*, 69(9):5439–5460.

Wang, Y., Currim, F., and Ram, S. (2022). Deep learning of spatiotemporal patterns for urban mobility prediction using big data. *Information Systems Research*, 33(2):579–598.

Wang, Y., Yahav, I., and Padmanabhan, B. (2024). Smart testing with vaccination: A bandit algorithm for active sampling for managing covid-19. *Information Systems Research*, 35(1):120–144.

Wu, F. and Wu, L. (2019). DeepETA: a spatial-temporal sequential neural network model for estimating time of arrival in package delivery system. In *Proceedings of the AAAI conference on artificial intelligence*, volume 33, pages 774–781.

Xie, J., Zhang, Z., Liu, X., and Zeng, D. (2021). Unveiling the hidden truth of drug addiction: A social media approach using similarity network-based deep learning. *Journal of Management Information Systems*, 38(1):166–195.

Yang, H., Qin, X., Ke, J., and Ye, J. (2020). Optimizing matching time interval and matching radius in on-demand ride-sourcing markets. *Transportation Research Part B: Methodological*, 131:84–105.

Yang, K., Lau, R. Y., and Abbasi, A. (2023). Getting personal: a deep learning artifact for text-based measurement of personality. *Information Systems Research*, 34(1):194–222.

Yin, J., Wang, Z., Feng, Y. K., and Liu, Y. (2022). Modeling behavioral dynamics in digital content consumption: An attention-based neural point process approach with applications in video games. *Marketing Science, Forthcoming*.

Yu, B., Yin, H., and Zhu, Z. (2017). Spatio-temporal graph convolutional networks: A deep learning framework for traffic forecasting. *arXiv preprint arXiv:1709.04875*.

Yu, M. and Nagurney, A. (2013). Competitive food supply chain networks with application to fresh produce. *European Journal of Operational Research*, 224(2):273–282.

Zhang, D., Zhou, L., Tao, J., Zhu, T., and Gao, G. (2024a). Ketch: A knowledge-enhanced transformer-based approach to suicidal ideation detection from social media content. *Information Systems Research*.

Zhang, H., Zhao, X., Fang, X., and Chen, B. (2024b). Proactive resource request for disaster response: A deep learning-based optimization model. *Information Systems Research*, 35(2):528–550.

Zhang, L., Wu, X., Liu, Y., Zhou, X., Cao, Y., Xu, Y., Cui, L., and Miao, C. (2023). Estimating package arrival time via heterogeneous hypergraph neural network. *Expert Systems with Applications*, page 121740.

Zhou, F., Li, L., Zhang, K., and Trajcevski, G. (2021). Urban flow prediction with spatial-temporal neural odes. *Transportation Research Part C: Emerging Technologies*, 124:102912.

Zhou, J., Cui, G., Hu, S., Zhang, Z., Yang, C., Liu, Z., Wang, L., Li, C., and Sun, M. (2020). Graph neural networks: A review of methods and applications. *AI Open*, 1:57–81.

## Appendix A: Notation

Table 3 Notation for S<sup>2</sup>-ODE.

| Notation                                                     | Meaning                                                                            |
|--------------------------------------------------------------|------------------------------------------------------------------------------------|
| $D$                                                          | Dynamic graph                                                                      |
| $S$                                                          | Static graph                                                                       |
| $\chi$                                                       | Type of centers, Ori or Des                                                        |
| $m$                                                          | Type of graphs, $D$ , $S_{\text{Ori}}$ , and $S_{\text{Des}}$                      |
| $d$                                                          | Dimensions of hidden layers                                                        |
| $d_1$                                                        | Dimensions of features of centers                                                  |
| $d_2$                                                        | Dimensions of features of orders                                                   |
| $d'$                                                         | Dimensions of output embedding of edge                                             |
| $\mathcal{X}$                                                | Trajectory sequence                                                                |
| $X^t \in \mathbb{R}^{N \times d_1}$                          | Features of centers at time $t$                                                    |
| $\mathcal{G}^m$                                              | Snapshot sequence of graphs of type $m$                                            |
| $G^{t,m}$                                                    | Graphs of type $m$ at time $t$                                                     |
| $\mathcal{V}$                                                | Set of centers                                                                     |
| $\mathcal{E}^{t,m}$                                          | Set of edges at time $t$ of graph type $m$                                         |
| $A^{t,m} \in \mathbb{R}^{N \times N}$                        | Weighted trajectory matrix of graph $G^{t,m}$                                      |
| $w_{j(t) \to i(t)}^m \in \mathbb{R}^1$                       | The $j-i$ entry of $A^{t,m}$                                                       |
| $h_{i(t)}^\chi \in \mathbb{R}^d$                             | Latent representations of center $i$ of center type $\chi$                         |
| $e_{j(t) \to i(t)}^{m,l} \in \mathbb{R}^1$                   | Encoded influence between center $j$ and $i$ of graph type $m$ at layer $l$        |
| $\alpha_{j(t) \to i(t)}^{m,l} \in \mathbb{R}^1$              | Attention score between center $j$ and $i$ of graph type $m$ at layer $l$          |
| $z_i^{t,\chi} \in \mathbb{R}^d$                              | Latent dynamics of center $i$ of type $\chi$ at time $t$                           |
| $z_{j \to i}^{t,\text{Ori} \to \text{Des}} \in \mathbb{R}^d$ | Latent dynamics of delivery route from $j$ to $i$                                  |
| $\xi_{k,j \to i}^t \in \mathbb{R}^{d_2}$                     | Features of the $k$ -th order in the delivery route from $j$ to $i$                |
| $y_{k,j \to i}^t \in \mathbb{R}^1$                           | True delivery time of the $k$ -th order in the delivery route from $j$ to $i$      |
| $\hat{y}_{k,j \to i}^t \in \mathbb{R}^1$                     | Predicted delivery time of the $k$ -th order in the delivery route from $j$ to $i$ |

Table 4 Parameters for S<sup>2</sup>-ODE

| $\mathbf{b}$   | $\mathbb{R}^d$                |
|----------------|-------------------------------|
| $\mathbf{W}_1$ | $\mathbb{R}^{d \times (d+1)}$ |
| $\mathbf{W}_2$ | $\mathbb{R}^{2d \times d}$    |
| $\mathbf{W}_3$ | $\mathbb{R}^{1 \times d}$     |
| $\mathbf{W}_4$ | $\mathbb{R}^{d \times d}$     |
| $\mathbf{W}_5$ | $\mathbb{R}^{d \times d}$     |
| $\mathbf{W}_6$ | $\mathbb{R}^{2d \times d}$    |
| $\mathbf{W}_7$ | $\mathbb{R}^{d \times d}$     |
| $\mathbf{W}_y$ | $\mathbb{R}^{d \times d'}$    |
| $\mathbf{W}_z$ | $\mathbb{R}^{d \times d}$     |

## Appendix B: Preliminaries of Ordinary Differential Equations

In multi-agent dynamical systems, ODEs have been employed to depict how the state of a system changes over continuous time. To understand continuous-time dynamics, let us start with a discrete-time system. A discrete-time system’s evolution can be modeled as

$$z_{t+1}=z_t+f_t(z_t;\theta_t),$$
 (15)

where  $z_t$  represents the hidden state at time  $t$ ;  $f_t(z_t;\theta_t)$  is a function parameterized by  $\theta_t$  describing the dynamics at time  $t$ . In particular,  $z_0$  represents the initial state. For example, in the population growth model,  $z_t$  denotes the population at time  $t$ . Equation (15) describes the change in population from time  $t$  to  $t+1$  using the function  $f_t(z_t;\theta_t)$ .

When the time step changes to a smaller gap  $\Delta t$ , the dynamics of the state are captured as

$$\frac{z_{t+\Delta t}-z_t}{\Delta t}=f_t(z_t;\theta_t).$$

To pass to continuous time variables, we take an infinitesimal change of time  $t$ . That is, by letting  $\Delta t$  go to zero, we can use the following differential equation to model the system evolution:

$$\frac{dz_t}{dt}=f_t(z_t;\theta_t).$$
 (16)

In the population growth model, for example,  $f_t(z_t;\theta_t)$  can be interpreted as the increase rate at time  $t$  (Coleman 2006). Starting from the initial state  $z_0$ ,  $z_T$  is computed as the solution to the ODE, where  $T$  represents the time step that we aim to predict:

$$z_T=\underbrace{z_0}_{\text{initial state}}+\int_0^T\underbrace{f_t(z_t;\theta)}_{\text{dynamics at time } t}dt.$$
 (17)

The initial state  $z_0$  and the differential equation  $f_t(z_t;\theta)$  are the two key components of an ordinary differential equation.

Recently, Chen et al. (2018) introduced neural ordinary differential equations (Neural ODEs), which leverage neural networks to parameterize ODE functions, enabling the learning of these functions directly from data. In the limit of adding more layers and taking smaller steps, they parameterize the continuous dynamics of hidden units using ODEs specified by a neural network. In particular,  $f_t(z_t;\theta_t)$  is an (unknown) kernel function, which is some dense or convolutional non-linear function parameterized by  $\theta_t$ . This kernel function will be learned from the data.

## Appendix C: Details of Revenue-based Reconstruction Loss

In this section, we elaborate on how the revenue-based reconstruction loss functions as an Evidence Lower Bound (ELBO).

Given the original graph  $\mathcal{G}$ , apply a mapping  $f:\mathbb{R}\rightarrow\mathbb{R}$  on the edge weight of  $\mathcal{G}$ , i.e.,  $w_{j(t)\rightarrow i(t)}$ . Then we can construct a new graph  $\tilde{\mathcal{G}}$ , with weights  $\tilde{w}_{j(t)\rightarrow i(t)}=f(w_{j(t)\rightarrow i(t)})$ .

We conduct the following analysis for each  $(j(t), i(t))$  pair. For ease of notation, let  $\tilde{w}=\tilde{w}_{j(t)\rightarrow i(t)}$ . Since node-level features are aggregated from edge-level features, edge weights are sufficient to represent all the information in the graph, that is,  $q_\phi(\mathbf{Z}^0|w)$  is equivalent to  $q_\phi(\mathbf{Z}^0|\mathcal{G})$ . Assume latent states  $\mathbf{Z}^0$  have prior

distribution  $\mathbf{Z}^0\sim\mathcal{N}(0,1)$ , and posterior distribution  $q_\phi(\mathbf{Z}^0|\tilde{w})$ , which is also a normal distribution  $\mathcal{N}(\mu,\sigma^2)$ . Furthermore, we assume that  $p_\theta(\tilde{w}|\mathbf{Z}^0)$  is a combination of two half normal distributions to allow asymmetry,

$$p_\theta(\tilde{w}|\mathbf{Z}^0)=\frac{\sqrt{2}}{\sigma_1\sqrt{\pi}}\exp\left(-\frac{(\tilde{w}-\mu')^2}{2\sigma_1^2}\right)\mathbf{1}_{\tilde{w}>\mu'}+\frac{\sqrt{2}}{\sigma_2\sqrt{\pi}}\exp\left(-\frac{(\tilde{w}-\mu')^2}{2\sigma_2^2}\right)\mathbf{1}_{\tilde{w}\le\mu'}.$$
 (18)

where  $\mu',\sigma_1,\sigma_2$  are parameters.

We want to maximize the log-likelihood of  $\tilde{w}$ , then we have

$$\begin{aligned}\log p_\theta(\tilde{w})&=\ell(p_\theta,q_\phi)+D_{KL}(q_\phi,p_\theta)\\&\ge\ell(p_\theta,q_\phi)\\&=\int q_\phi(\mathbf{Z}^0|\tilde{w})\log\frac{p_\theta(\tilde{w},\mathbf{Z}^0)}{q_\phi(\mathbf{Z}^0|\tilde{w})}d\mathbf{Z}^0\\&=\int q_\phi(\mathbf{Z}^0|\tilde{w})\log\frac{p_\theta(\tilde{w}|\mathbf{Z}^0)p(\mathbf{Z}^0)}{q_\phi(\mathbf{Z}^0|\tilde{w})}d\mathbf{Z}^0\\&=\int q_\phi(\mathbf{Z}^0|\tilde{w})\log\frac{p(\mathbf{Z}^0)}{q_\phi(\mathbf{Z}^0|\tilde{w})}d\mathbf{Z}^0+\int q_\phi(\mathbf{Z}^0|\tilde{w})\log p_\theta(\tilde{w}|\mathbf{Z}^0)d\mathbf{Z}^0\\&=-D_{KL}(q_\phi,p)+\mathbb{E}_{q_\phi}[\log p_\theta(\tilde{w}|\mathbf{Z}^0)].\end{aligned}$$

Since the density function of  $\tilde{w}$  conditional on  $\mathbf{Z}^0$  is given by Equation (18), we can rewrite the reconstruction loss term as

$$\begin{aligned}\mathbb{E}_{q_\phi}[\log p_\theta(\tilde{w}|\mathbf{Z}^0)]&\approx\frac{1}{m}\sum_{i=1}^m\log p_\theta(\tilde{w}|\mathbf{Z}_i^0)\\&=\frac{1}{m}\sum_{i=1}^m\left(-\frac{(\tilde{w}-\mu')^2}{2\sigma_1^2}\mathbf{1}_{\tilde{w}>\mu'}-\frac{(\tilde{w}-\mu')^2}{2\sigma_2^2}\mathbf{1}_{\tilde{w}\le\mu'}+\left(\log\frac{\sqrt{2}}{\sigma_1\sqrt{\pi}}\mathbf{1}_{\tilde{w}>\mu'}+\log\frac{\sqrt{2}}{\sigma_2\sqrt{\pi}}\mathbf{1}_{\tilde{w}\le\mu'}\right)\right).\end{aligned}$$

Furthermore,  $\sigma_1$  and  $\sigma_2$  can be any positive number. Specifically, appropriate choices of  $\sigma_1$  and  $\sigma_2$  allow  $\frac{1}{2\sigma_1^2}$  and  $\frac{1}{2\sigma_2^2}$  to correspond to the penalties for early and late orders, respectively.

## Appendix D: Analysis of the Importance of Spatially Proximate Centers

We next analyze the importance of adding information about spatial neighbors. The goal is to understand whether the interconnectivity within the delivery network is necessary to refine the accuracy of delivery time forecasts. Our refined analysis incorporates a likelihood ratio test to evaluate the contribution of spatial network data. The statistic of the likelihood ratio test 10677.73 with a corresponding *p*-value is 0.00 allows us to reject the null hypothesis, which refers to the fit of the time series model without spatial information the same as the model with spatial information. It indicates the necessity of adopting the spatially informed models over traditional time series methods. Crucially, our investigation studies the influence of delays at neighboring centers, both at the origins and destinations of deliveries. The regression analysis, applied to residuals after accounting for known predictors like historical delivery time and order volumes, demonstrates the significance of spatially proximate center delays. With coefficients that are statistically significant, our results highlight the substantial impact that the disruptions in neighboring centers have on overall delivery efficiency.

**Table 5** First regression on exogenous variable

|                                                  | Delivery time |
|--------------------------------------------------|---------------|
| Previous delivery time                           | 0.84** (0.00) |
| Number of orders processed in origin center      | 0.67** (0.01) |
| Number of orders processed in destination center | 3.13** (0.03) |
| Obs                                              | 281866        |
| Adj. R <sup>2</sup>                              | 0.75          |
| F-stat                                           | 275826.58     |

**Table 6** Second regression on residual

|                                           | Residual of first regression |
|-------------------------------------------|------------------------------|
| Spatial information of destination center | 0.01** (0.00)                |
| Spatial information of origin center      | 0.01** (0.00)                |
| Obs                                       | 281866                       |
| Adj. R <sup>2</sup>                       | 0.02                         |
| F-stat                                    | 3381.03                      |

## Appendix E: Additional Results

### E.1. Spatial and Origin-Destination Delay Correlation Analysis

We present spatial and origin-destination delay correlation analysis in Figure E1. The green bins represent the correlation of delays between origin and destination centers, showing how delays at the origin center influence the delivery times at the destination. The concentration of green bins around 0.2 suggests that, in many cases, there doesn’t exist very strong relationship between delays at the origin and the corresponding delays at the destination. However, the density curve for origin-destination pairs (the blue line) indicates that while most correlations are clustered near 0.2, a small number of origin-destination pairs exhibit stronger correlations above 0.6, as seen in the broad tail of the distribution. The reason is that some distribution centers serve as origin and destination center at the same time.

In contrast, the yellow bins represent the correlation of delays between each center and its neighboring centers. The density curve for spatial correlations (the orange line) is more concentrated, indicating the most delay correlations between neighboring centers is around 0.25 while there is a peak at 0.5. This suggests that some centers experience delays that are strongly correlated with their neighbors, likely due to shared operational or geographical factors, while other centers show weaker correlations with their neighbors.

Overall, the figure highlights that spatial information tends to have a broader impact on delay correlations compared to the more localized effect of origin-destination delays. This suggests that delays within the network are more likely to be influenced by neighboring centers than by the specific origin-destination pair.

**Legend Items:**

- Origin-Destination
- Spatial Information
- Density of Origin-Destination
- Density of Spatial Information

**Axis Labels:** Frequency (Y-axis), Correlation (X-axis)

| Correlation | Density of Origin-Destination (Approx. Frequency) | Density of Spatial Information (Approx. Frequency) |
|-------------|---------------------------------------------------|----------------------------------------------------|
| -0.50       | ~0.2                                              | ~0.0                                               |
| 0.00        | ~1.5                                              | ~0.8                                               |
| 0.25        | ~2.0 (Peak)                                       | ~1.2                                               |
| 0.50        | ~1.0                                              | ~1.5 (Peak)                                        |
| 0.75        | ~0.0                                              | ~0.8                                               |
| 1.00        | N/A                                               | ~0.2                                               |
| 1.25        | N/A                                               | ~0.0                                               |

![](_page_39_Figure_2.jpeg)

Figure E1 Correlation of delays.**Axis Labels:** Correlation ( $\rho$ ) (Y-axis), Number of lags (hours) (X-axis)

**Legend Items:** Partial Autocorrelation Function, Autocorrelation Function

| Number of lags (hours) | ACF (Autocorrelation Function) | PACF (Partial Autocorrelation Function) |
|------------------------|--------------------------------|-----------------------------------------|
| 0                      | 1.0                            | 1.0                                     |
| 5                      | ~0.2                           | ~0.05                                   |
| 10                     | ~0.15                          | ~0.02                                   |
| 20                     | ~0.1                           | ~0.02                                   |
| 30                     | ~0.12                          | ~0.02                                   |
| 40                     | ~0.1                           | ~0.02                                   |
| 50                     | ~0.1                           | ~0.02                                   |

![](_page_39_Figure_4.jpeg)

Figure E2 Decay of temporal delays via (Partial) Autocorrelation Analysis.

### E.2. Performance Comparison with Benchmarks

We present the performance comparisons with benchmarks in Table E3-E3b.

**Table E3** Performance on different metrics(a) Performance Evaluations

| Models <sup>1</sup> | July              |                   |                    | August |                   |                    | September |                   |                    |
|---------------------|-------------------|-------------------|--------------------|--------|-------------------|--------------------|-----------|-------------------|--------------------|
|                     | MAPE <sup>2</sup> | Revenue loss (\$) | Batching loss (\$) | MAPE   | Revenue loss (\$) | Batching loss (\$) | MAPE      | Revenue loss (\$) | Batching loss (\$) |
| CQRF                | 0.4968            | 1.5501            | 1.5226             | 0.4796 | 1.6298            | 1.7548             | 0.6303    | 2.1438            | 2.2003             |
| SAA                 | 0.8893            | 2.7668            | 2.7274             | 0.8245 | 2.6836            | 2.6863             | 0.9390    | 2.9640            | 2.9399             |
| DNN                 | 0.4165            | 1.2566            | 1.2556             | 0.4141 | 1.3806            | 1.3615             | 0.5476    | 1.7747            | 1.7408             |
| Regression Tree     | 0.4931            | 1.5286            | 1.5137             | 0.5551 | 1.9349            | 1.9181             | 0.6750    | 2.2033            | 2.1834             |
| Quantile Regression | 0.4658            | 1.2440            | 1.2554             | 0.4426 | 1.2019            | 1.2123             | 0.4946    | 1.3299            | 1.3202             |
| AdaBoost            | 0.8072            | 2.6977            | 2.6629             | 0.8949 | 3.2337            | 3.2101             | 1.0702    | 3.7450            | 3.7220             |
| Gradient Boosting   | 0.4707            | 1.4845            | 1.5086             | 0.4987 | 1.7225            | 1.7061             | 0.6105    | 2.0254            | 2.0238             |
| OD-TTE              | 0.4560            | 1.3384            | 1.3225             | 0.4291 | 1.3150            | 1.2996             | 0.4545    | 1.4158            | 1.3952             |
| NRI                 | 0.3465            | 0.9707            | 1.0348             | 0.3745 | 1.2844            | 1.2556             | 0.3522    | 1.3367            | 1.3691             |
| CG-ODE              | 0.3986            | 1.1081            | 1.1451             | 0.4446 | 1.2414            | 1.5112             | 0.4372    | 1.2401            | 1.7951             |
| H <sup>2</sup> GNN  | 0.4824            | 1.5481            | 1.5181             | 0.5843 | 2.1383            | 2.5319             | 0.4688    | 1.4622            | 1.5394             |
| S <sup>2</sup> -ODE | 0.3079            | 0.6991            | 0.7025             | 0.3294 | 0.7626            | 0.7604             | 0.3165    | 0.7069            | 0.7090             |

(b) Percentage Differences Relative to S<sup>2</sup>-ODE

| Models              | July     |                  |                   | August   |                  |                   | September |                  |                   |
|---------------------|----------|------------------|-------------------|----------|------------------|-------------------|-----------|------------------|-------------------|
|                     | MAPE (%) | Revenue loss (%) | Batching loss (%) | MAPE (%) | Revenue loss (%) | Batching loss (%) | MAPE (%)  | Revenue loss (%) | Batching loss (%) |
| CQRF                | 61.35    | 121.73           | 116.74            | 45.6     | 113.72           | 130.77            | 99.15     | 203.27           | 210.34            |
| SAA                 | 188.83   | 295.77           | 288.24            | 150.3    | 251.9            | 253.27            | 196.68    | 319.3            | 314.65            |
| DNN                 | 35.27    | 79.75            | 78.73             | 25.71    | 81.04            | 79.05             | 73.02     | 151.05           | 145.53            |
| Regression Tree     | 60.15    | 118.65           | 115.47            | 68.52    | 153.72           | 152.25            | 113.27    | 211.68           | 207.95            |
| Quantile Regression | 51.28    | 77.94            | 78.7              | 34.37    | 57.61            | 59.43             | 56.27     | 88.13            | 86.21             |
| AdaBoost            | 162.16   | 285.88           | 279.06            | 171.68   | 324.04           | 322.16            | 238.14    | 429.78           | 424.96            |
| Gradient Boosting   | 52.87    | 112.34           | 114.75            | 51.4     | 125.87           | 124.37            | 92.89     | 186.52           | 185.44            |
| OD-TTE              | 48.1     | 91.45            | 88.26             | 30.27    | 72.44            | 70.91             | 43.6      | 100.28           | 96.78             |
| NRI                 | 12.54    | 38.85            | 47.3              | 13.69    | 68.42            | 65.12             | 11.28     | 89.09            | 93.1              |
| CG-ODE              | 29.46    | 58.5             | 63.0              | 34.97    | 62.79            | 98.74             | 38.14     | 75.43            | 153.19            |
| H <sup>2</sup> GNN  | 56.67    | 121.44           | 116.1             | 77.38    | 180.4            | 232.97            | 48.12     | 106.85           | 117.12            |

### E.3. Ablation Studies on Economic Values

We present the ablation analysis on revenue loss for data and model components design in Section 4.4 in Tables E4–E4b.

<sup>1</sup> CQRF (Salari et al. 2022), SAA (Guin 2006), DNN (Gao et al. 2021), Regression Tree (Guo et al. 2022), Quantile Regression (Sun et al. 2012), AdaBoost (Khiari and Olaverri-Monreal 2020), NRI (Kipf et al. 2018), Gradient Boosting (Khiari and Olaverri-Monreal 2020), OD-TTE (de Araujo and Etemad 2021), NRI (Kipf et al. 2018), CG-ODE (Huang et al. 2021), H<sup>2</sup>GNN (Zhang et al. 2023)

<sup>2</sup> MAPE stands for the mean absolute percentage error of predictions relative to the actual delivery time.

Table E4 Ablation Studies(a) Performance Evaluations

| Models                  | July   |                   |                    | August |                   |                    | September |                   |                    |
|-------------------------|--------|-------------------|--------------------|--------|-------------------|--------------------|-----------|-------------------|--------------------|
|                         | MAPE   | Revenue loss (\$) | Batching loss (\$) | MAPE   | Revenue loss (\$) | Batching loss (\$) | MAPE      | Revenue loss (\$) | Batching loss (\$) |
| S <sup>2</sup> -ODE     | 0.3079 | 0.6991            | 0.7025             | 0.3294 | 0.7626            | 0.7604             | 0.3165    | 0.7069            | 0.7090             |
| Trained with MSE        | 0.3894 | 1.1268            | 1.1580             | 0.4443 | 1.3893            | 1.1968             | 0.5894    | 1.7070            | 1.3293             |
| Fully Connected Network | 0.3301 | 0.7475            | 0.7451             | 0.3314 | 0.7859            | 0.7859             | 0.3353    | 0.7402            | 0.7313             |
| Remove Half Edges       | 0.3250 | 0.7441            | 0.7461             | 0.3417 | 0.7948            | 0.7984             | 0.3392    | 0.7737            | 0.7730             |
| Same O/D Embedding      | 0.3094 | 0.8291            | 0.8228             | 0.3382 | 0.9683            | 0.8743             | 0.3279    | 0.9050            | 0.8914             |
| Discrete Dynamics       | 0.3134 | 0.7388            | 0.7440             | 0.3327 | 0.8032            | 0.8006             | 0.3304    | 0.7724            | 0.7821             |
| Static Network          | 0.3060 | 0.8009            | 0.7995             | 0.3661 | 1.0484            | 1.0340             | 0.3422    | 0.9653            | 0.9563             |

(b) Percentage Differences Relative to S<sup>2</sup>-ODE

| Models                  | July     |                  |                   | August   |                  |                   | September |                  |                   |
|-------------------------|----------|------------------|-------------------|----------|------------------|-------------------|-----------|------------------|-------------------|
|                         | MAPE (%) | Revenue loss (%) | Batching loss (%) | MAPE (%) | Revenue loss (%) | Batching loss (%) | MAPE (%)  | Revenue loss (%) | Batching loss (%) |
| Trained with MSE        | 26.47    | 61.18            | 64.84             | 34.88    | 82.18            | 57.39             | 86.22     | 141.48           | 87.49             |
| Fully Connected Network | 7.21     | 6.92             | 6.06              | 0.61     | 3.06             | 3.35              | 5.94      | 4.71             | 3.15              |
| Remove Half Edges       | 5.55     | 6.44             | 6.21              | 3.73     | 4.22             | 5.0               | 7.17      | 9.45             | 9.03              |
| Same O/D Embedding      | 0.49     | 18.6             | 17.12             | 2.67     | 26.97            | 14.98             | 3.6       | 28.02            | 25.73             |
| Discrete Dynamics       | 1.79     | 5.68             | 5.91              | 1.0      | 5.32             | 5.29              | 4.39      | 9.27             | 10.31             |
| Static Network          | -0.62    | 14.56            | 13.81             | 11.14    | 37.48            | 35.98             | 8.12      | 36.55            | 34.88             |